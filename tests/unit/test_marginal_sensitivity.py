"""X82 part H: marginal sensitivity model bounds (``cleverly.sensitivity.marginal``).

The exact checks run on a finite law expanded into rows in proportion to its probabilities, so
a sample mean over the rows is the population expectation. The sharp value of each arm bound is
the linear program of the model, solved by ``scipy.optimize.linprog``.
"""

from __future__ import annotations

import dataclasses
import functools
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression, QuantileRegressor

from cleverly.assessment import _marginal_item
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import interval_reference
from cleverly.inference.cluster import influence_variance
from cleverly.interventions import Incremental
from cleverly.sensitivity import marginal as marginal_module
from cleverly.sensitivity.marginal import (
    MSM_BOUND_INSTRUMENT,
    _binary_side,
    _continuous_side,
    marginal_bound_refusal,
    marginal_sensitivity_bounds,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    DESCRIPTIVE_SENTENCE,
    CalibrationScope,
    VerdictEvidence,
)
from tests.conftest import linear_drtmle, uncorrected_variance

pytestmark = pytest.mark.xdist_group("marginal_sensitivity")


# ---------------------------------------------------------------------------------------
# The finite law


#: P(W = w), P(A = 1 | W = w), and the law of Y given (A, W) on the support SUPPORT.
W_PROBABILITY = (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4))
PROPENSITY = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
SUPPORT = (0.0, 1.0, 2.0, 4.0, 7.0)
#: Y | A = a, W = w, one row of probabilities over SUPPORT per (a, w).
OUTCOME_LAW = {
    (1, 0): (Fraction(1, 10), Fraction(2, 10), Fraction(3, 10), Fraction(2, 10), Fraction(2, 10)),
    (1, 1): (Fraction(3, 10), Fraction(1, 10), Fraction(1, 10), Fraction(4, 10), Fraction(1, 10)),
    (1, 2): (Fraction(2, 10), Fraction(2, 10), Fraction(2, 10), Fraction(2, 10), Fraction(2, 10)),
    (0, 0): (Fraction(4, 10), Fraction(3, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)),
    (0, 1): (Fraction(1, 10), Fraction(4, 10), Fraction(2, 10), Fraction(2, 10), Fraction(1, 10)),
    (0, 2): (Fraction(1, 10), Fraction(1, 10), Fraction(1, 10), Fraction(3, 10), Fraction(4, 10)),
}
#: Binary outcome law P(Y = 1 | A = a, W = w).
BINARY_LAW = {
    (1, 0): Fraction(1, 5),
    (1, 1): Fraction(3, 5),
    (1, 2): Fraction(9, 10),
    (0, 0): Fraction(1, 10),
    (0, 1): Fraction(2, 5),
    (0, 2): Fraction(7, 10),
}


def lp_sharp(values: np.ndarray, probabilities: np.ndarray, gamma: float, upper: bool) -> float:
    """sup (or inf) of E[w Y] over Gamma^{-1} <= w <= Gamma with E[w] = 1."""
    sign = -1.0 if upper else 1.0
    solved = linprog(
        sign * values * probabilities,
        A_eq=probabilities[None, :],
        b_eq=[1.0],
        bounds=[(1.0 / gamma, gamma)] * len(values),
        method="highs",
    )
    assert solved.success
    return float(sign * solved.fun)


def dual_value(values: np.ndarray, probabilities: np.ndarray, gamma: float, q: float) -> float:
    """q + E[phi_Gamma(Y - q)] at one q."""
    residual = values - q
    phi = np.where(residual > 0, gamma, 1.0 / gamma) * residual
    return float(q + np.sum(probabilities * phi))


def quantile(values: np.ndarray, probabilities: np.ndarray, tau: float) -> float:
    """The smallest support point whose cumulative probability reaches tau."""
    cumulative = np.cumsum(probabilities)
    return float(values[np.searchsorted(cumulative, tau - 1e-12)])


def expand(binary: bool) -> dict[str, np.ndarray]:
    """Rows in exact proportion to the finite law (common denominator 800)."""
    w_rows, a_rows, y_rows = [], [], []
    total = 800
    for w, (pw, pa) in enumerate(zip(W_PROBABILITY, PROPENSITY, strict=True)):
        for a, share in ((1, pa), (0, 1 - pa)):
            cell = pw * share
            if binary:
                p = BINARY_LAW[(a, w)]
                for y, py in ((1.0, p), (0.0, 1 - p)):
                    count = cell * py * total
                    assert count.denominator == 1
                    w_rows += [w] * int(count)
                    a_rows += [a] * int(count)
                    y_rows += [y] * int(count)
            else:
                for y, py in zip(SUPPORT, OUTCOME_LAW[(a, w)], strict=True):
                    count = cell * py * total
                    assert count.denominator == 1
                    w_rows += [w] * int(count)
                    a_rows += [a] * int(count)
                    y_rows += [y] * int(count)
    return {"w": np.asarray(w_rows), "a": np.asarray(a_rows, float), "y": np.asarray(y_rows)}


def law_mean(a: int, w: int, binary: bool) -> float:
    if binary:
        return float(BINARY_LAW[(a, w)])
    return float(sum(y * float(p) for y, p in zip(SUPPORT, OUTCOME_LAW[(a, w)], strict=True)))


def law_values(a: int, w: int, binary: bool) -> tuple[np.ndarray, np.ndarray]:
    if binary:
        p = float(BINARY_LAW[(a, w)])
        return np.array([0.0, 1.0]), np.array([1.0 - p, p])
    return np.asarray(SUPPORT), np.asarray([float(p) for p in OUTCOME_LAW[(a, w)]])


def sharp_arm_bound(arm: int, gamma: float, upper: bool, binary: bool) -> float:
    """E[1{A = arm} Y + 1{A != arm} rho(W)] with rho the LP optimum."""
    total = 0.0
    for w, (pw, pa) in enumerate(zip(W_PROBABILITY, PROPENSITY, strict=True)):
        share = float(pa) if arm == 1 else 1.0 - float(pa)
        values, probabilities = law_values(arm, w, binary)
        rho = lp_sharp(values, probabilities, gamma, upper)
        total += float(pw) * (share * law_mean(arm, w, binary) + (1.0 - share) * rho)
    return total


# ---------------------------------------------------------------------------------------
# The linear program and its dual


@pytest.mark.parametrize("gamma", [1.3, 2.0, 4.0])
@pytest.mark.parametrize("upper", [True, False])
def test_the_dual_at_the_tau_quantile_equals_the_linear_program(gamma: float, upper: bool) -> None:
    tau = gamma / (1 + gamma) if upper else 1 / (1 + gamma)
    gaps = []
    for key in OUTCOME_LAW:
        values, probabilities = law_values(key[0], key[1], binary=False)
        sharp = lp_sharp(values, probabilities, gamma, upper)
        q = quantile(values, probabilities, tau)
        if upper:
            dual = dual_value(values, probabilities, gamma, q)
        else:
            dual = -dual_value(-values, probabilities, gamma, -q)
        assert dual == pytest.approx(sharp, rel=1e-10, abs=1e-12)
        # Mutation control: the other side's quantile is still valid but misses the
        # optimum on some cell. A discrete law can put both quantiles on one atom.
        wrong = quantile(values, probabilities, 1 - tau)
        if upper:
            gap = dual_value(values, probabilities, gamma, wrong) - sharp
        else:
            gap = sharp + dual_value(-values, probabilities, gamma, -wrong)
        assert gap >= -1e-12
        gaps.append(gap)
    assert max(gaps) > 1e-6


def test_weak_duality_any_quantile_gives_a_valid_bound() -> None:
    values, probabilities = law_values(1, 0, binary=False)
    sharp = lp_sharp(values, probabilities, 2.0, upper=True)
    median = quantile(values, probabilities, 0.5)
    assert dual_value(values, probabilities, 2.0, median) > sharp + 1e-6
    for q in np.linspace(-1.0, 8.0, 37):
        assert dual_value(values, probabilities, 2.0, q) >= sharp - 1e-12


@pytest.mark.parametrize("gamma", [1.25, 2.0, 5.0])
def test_the_binary_closed_form_is_the_linear_program(gamma: float) -> None:
    for p in np.linspace(0.01, 0.99, 25):
        values, probabilities = np.array([0.0, 1.0]), np.array([1 - p, p])
        upper = min(gamma * p, 1 - (1 - p) / gamma)
        lower = max(1 - gamma + gamma * p, p / gamma)
        assert upper == pytest.approx(lp_sharp(values, probabilities, gamma, True), abs=1e-10)
        assert lower == pytest.approx(lp_sharp(values, probabilities, gamma, False), abs=1e-10)
    # Mutation control: the odds-ratio form of another sensitivity model is not this bound.
    share = 0.3
    odds_form = gamma * share / (gamma * share + 1 - share)
    assert odds_form != pytest.approx(min(gamma * share, 1 - (1 - share) / gamma), abs=1e-6)


# ---------------------------------------------------------------------------------------
# The estimator at the population


def population_inputs(arm: int, binary: bool) -> dict[str, np.ndarray]:
    rows = expand(binary)
    e1 = np.asarray([float(PROPENSITY[w]) for w in rows["w"]])
    e = e1 if arm == 1 else 1.0 - e1
    mu = np.asarray([law_mean(arm, int(w), binary) for w in rows["w"]])
    treated = (rows["a"] == arm).astype(float)
    return {"y": rows["y"], "w": rows["w"], "treated": treated, "e": e, "mu": mu}


@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("gamma", [1.5, 3.0])
def test_the_binary_side_reproduces_the_sharp_bound(arm: int, upper: bool, gamma: float) -> None:
    inputs = population_inputs(arm, binary=True)
    side = _binary_side(
        inputs["y"], inputs["treated"], inputs["e"], inputs["mu"], gamma, upper=upper
    )
    assert side.value == pytest.approx(sharp_arm_bound(arm, gamma, upper, True), rel=1e-12)


def test_the_binary_side_is_doubly_valid() -> None:
    """Exact mu and a wrong e: sharp. Exact e and a wrong mu: still a valid upper bound."""
    gamma = 2.0
    inputs = population_inputs(1, binary=True)
    sharp = sharp_arm_bound(1, gamma, True, True)
    wrong_e = np.clip(inputs["e"] + 0.15 * (inputs["w"] - 1), 0.05, 0.95)
    side = _binary_side(inputs["y"], inputs["treated"], wrong_e, inputs["mu"], gamma, True)
    assert side.value == pytest.approx(sharp, rel=1e-12)
    wrong_mu = np.full_like(inputs["mu"], 0.5)
    side = _binary_side(inputs["y"], inputs["treated"], inputs["e"], wrong_mu, gamma, True)
    assert side.value >= sharp - 1e-12
    # Mutation control: with both nuisances wrong the bound is no longer the sharp value,
    # so the exact checks above see each nuisance.
    side = _binary_side(inputs["y"], inputs["treated"], wrong_e, wrong_mu, gamma, True)
    assert abs(side.value - sharp) > 1e-3


class Oracle:
    """A regressor that ignores its training rows and returns a declared function of W."""

    def __init__(self, table: dict[int, float]) -> None:
        self.table = table

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"table": self.table}

    def set_params(self, **params: Any) -> Oracle:
        self.table = params["table"]
        return self

    def fit(self, x: np.ndarray, y: np.ndarray) -> Oracle:
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray([self.table[int(w)] for w in x[:, 0]])


def oracle_tables(arm: int, gamma: float, upper: bool) -> tuple[dict[int, float], dict[int, float]]:
    """The tau-quantile of sign * Y and the conditional mean of its tail pseudo-outcome."""
    tau = gamma / (1 + gamma)
    sign = 1.0 if upper else -1.0
    quantiles, tails = {}, {}
    for w in range(3):
        values, probabilities = law_values(arm, w, binary=False)
        signed = sign * values
        order = np.argsort(signed)
        q = quantile(signed[order], probabilities[order], tau)
        quantiles[w] = q
        tails[w] = float(np.sum(probabilities * (q + np.maximum(signed - q, 0.0) / (1 - tau))))
    return quantiles, tails


@pytest.mark.parametrize("arm", [0, 1])
@pytest.mark.parametrize("upper", [True, False])
def test_the_continuous_side_reproduces_the_sharp_bound(arm: int, upper: bool) -> None:
    gamma = 2.0
    inputs = population_inputs(arm, binary=False)
    quantiles, tails = oracle_tables(arm, gamma, upper)
    assignment = np.arange(inputs["y"].shape[0]) % 5
    side = _continuous_side(
        inputs["w"][:, None].astype(float),
        inputs["y"],
        inputs["treated"],
        inputs["e"],
        inputs["mu"],
        gamma,
        upper,
        assignment,
        5,
        lambda tau: Oracle(quantiles),
        Oracle(tails),
        0,
    )
    assert side.value == pytest.approx(sharp_arm_bound(arm, gamma, upper, False), rel=1e-12)
    # Mutation control: the other side's quantile moves the value off the sharp bound.
    wrong, _ = oracle_tables(arm, gamma, not upper)
    moved = _continuous_side(
        inputs["w"][:, None].astype(float),
        inputs["y"],
        inputs["treated"],
        inputs["e"],
        inputs["mu"],
        gamma,
        upper,
        assignment,
        5,
        lambda tau: Oracle({w: -q for w, q in wrong.items()}),
        Oracle(tails),
        0,
    )
    assert abs(moved.value - side.value) > 1e-3


def gaussian_population(rows_per_cell: int = 4000) -> dict[str, np.ndarray]:
    """Y | A = 1, W = w is N(w, 1), held as equal-weight quantile-grid rows; P(A = 1 | W) = 1/2."""
    grid = norm.ppf((np.arange(rows_per_cell) + 0.5) / rows_per_cell)
    w_rows, a_rows, y_rows = [], [], []
    for w in range(3):
        for a in (1.0, 0.0):
            w_rows.append(np.full(rows_per_cell, w))
            a_rows.append(np.full(rows_per_cell, a))
            y_rows.append(w + grid)
    w_all = np.concatenate(w_rows)
    return {
        "w": w_all,
        "treated": np.concatenate(a_rows),
        "y": np.concatenate(y_rows),
        "e": np.full(w_all.shape[0], 0.5),
        "mu": w_all.astype(float),
    }


def side_at_quantile(population: dict[str, np.ndarray], gamma: float, q: dict[int, float]) -> float:
    """The upper arm-1 side with the quantile oracle at ``q`` and the exact tail regression."""
    tau = gamma / (1 + gamma)
    rows = population["treated"] > 0.5
    tails = {}
    for w, value in q.items():
        y = population["y"][rows & (population["w"] == w)]
        tails[w] = float(np.mean(value + np.maximum(y - value, 0.0) / (1 - tau)))
    side = _continuous_side(
        population["w"][:, None].astype(float),
        population["y"],
        population["treated"],
        population["e"],
        population["mu"],
        gamma,
        True,
        np.arange(population["y"].shape[0]) % 5,
        5,
        lambda tau: Oracle(q),
        Oracle(tails),
        0,
    )
    return side.value


def test_the_quantile_enters_the_side_at_second_order() -> None:
    """Orthogonality: an error delta in the tau-quantile moves the side by O(delta^2).

    The ratio of the moves at 2 delta and delta is 4 near the tau-quantile. Mutation
    control: near the (1 - tau)-quantile the side moves at first order, with ratio 2.
    """
    gamma = 2.0
    population = gaussian_population()

    def moves(level: float) -> tuple[float, float]:
        base = {w: w + float(norm.ppf(level)) for w in range(3)}
        at = side_at_quantile(population, gamma, base)
        return tuple(  # type: ignore[return-value]
            side_at_quantile(population, gamma, {w: v + delta for w, v in base.items()}) - at
            for delta in (0.1, 0.2)
        )

    small, large = moves(gamma / (1 + gamma))
    assert small > 0.0
    assert large / small == pytest.approx(4.0, rel=0.05)
    small, large = moves(1 / (1 + gamma))
    assert 1.5 < large / small < 2.5
    assert abs(small) > 0.02


def test_the_correction_weight_is_the_odds_of_the_other_arm() -> None:
    """Mutation control: weight 1/e in place of (1 - e)/e breaks the exact value."""
    gamma = 2.0
    inputs = population_inputs(1, binary=True)
    wrong_mu = np.full_like(inputs["mu"], 0.5)
    y, t, e = inputs["y"], inputs["treated"], inputs["e"]
    tau = gamma / (1 + gamma)
    q = (wrong_mu > 1 - tau).astype(float)
    rho = np.minimum(1 - 1 / gamma + wrong_mu / gamma, gamma * wrong_mu)
    r = q + np.where(y - q > 0, gamma, 1 / gamma) * (y - q)
    shipped = _binary_side(y, t, e, wrong_mu, gamma, True).value
    mutated = float(np.mean(t * y + (1 - t) * rho + t / e * (r - rho)))
    exact = float(np.mean(t * y + (1 - t) * rho + t * (1 - e) / e * (r - rho)))
    assert shipped == pytest.approx(exact, rel=1e-14)
    assert abs(mutated - exact) > 1e-3


def test_the_tail_regression_trains_on_quantiles_fitted_outside_its_fold() -> None:
    """Every quantile fit that feeds a training pseudo-outcome excludes the rows it predicts."""
    calls: list[tuple[frozenset[int], frozenset[int]]] = []

    class Recording(LinearRegression):
        def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Any:
            self._train = frozenset(np.round(x[:, 1]).astype(int).tolist())
            return super().fit(x[:, :1], y)

        def predict(self, x: Any) -> Any:
            calls.append((self._train, frozenset(np.round(x[:, 1]).astype(int).tolist())))
            return super().predict(x[:, :1])

    rng = np.random.default_rng(3)
    n = 200
    x = np.column_stack([rng.normal(size=n), np.arange(n)])
    treated = rng.binomial(1, 0.5, size=n).astype(float)
    y = x[:, 0] + rng.normal(size=n)
    assignment = np.arange(n) % 4
    _continuous_side(
        x,
        y,
        treated,
        np.full(n, 0.5),
        x[:, 0],
        2.0,
        True,
        assignment,
        4,
        lambda tau: Recording(),
        LinearRegression(),
        0,
    )
    assert calls
    for train, predicted in calls:
        assert not train & predicted


# ---------------------------------------------------------------------------------------
# Fits


def gaussian_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = w[:, 0] + a + rng.normal(size=n)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def binary_frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-(w[:, 0] + a - 0.5))))
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def gaussian_fit(frame: pd.DataFrame | None = None, **options: Any) -> Any:
    frame = gaussian_frame() if frame is None else frame
    columns = {
        key: options.pop(key) for key in ("id", "weights", "treatment_delta") if key in options
    }
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-12.0, 12.0),
            n_folds=5,
            **options,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"], **columns)
        .single()
    )


def binary_fit(frame: pd.DataFrame | None = None, **options: Any) -> Any:
    frame = binary_frame() if frame is None else frame
    return (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            n_folds=5,
            **options,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )


@pytest.fixture(scope="module")
def gaussian() -> Any:
    return gaussian_fit()


@pytest.fixture(scope="module")
def binary() -> Any:
    return binary_fit()


def aipw(result: Any, arm: float) -> float:
    nuisance = result.repeats[0].nuisance
    g = nuisance.propensity.bounded(result.config.g_bounds)
    index = list(nuisance.propensity.arms).index(arm)
    mu = nuisance.scaler.unscale_levels(np.asarray(nuisance.outcome.arms[arm]))
    treated = (np.asarray(result.data.treatment) == arm).astype(float)
    y = np.asarray(result.data.outcome, dtype=float)
    return float(np.mean(mu + treated / g[:, index] * (y - mu)))


@pytest.mark.parametrize("which", ["gaussian", "binary"])
def test_gamma_one_is_the_cross_fitted_aipw_estimate(which: str, request: Any) -> None:
    fit = request.getfixturevalue(which)
    bounds = marginal_sensitivity_bounds(fit, 1.0)
    row = bounds.rows[0]
    expected = aipw(fit, 1.0) - aipw(fit, 0.0)
    assert row.lower == pytest.approx(expected, rel=1e-12)
    assert row.upper == pytest.approx(expected, rel=1e-12)
    arm = marginal_sensitivity_bounds(fit, 1.0, estimand="ey1").rows[0]
    assert arm.lower == pytest.approx(aipw(fit, 1.0), rel=1e-12)


@pytest.mark.parametrize("which", ["gaussian", "binary"])
def test_the_bounds_widen_with_gamma(which: str, request: Any) -> None:
    fit = request.getfixturevalue(which)
    bounds = marginal_sensitivity_bounds(fit, (1.0, 1.5, 2.5))
    for before, after in zip(bounds.rows, bounds.rows[1:], strict=False):
        assert after.lower < before.lower
        assert after.upper > before.upper
    for row in bounds.rows:
        assert row.lower_limit < row.lower <= row.upper < row.upper_limit
    assert bounds.null == 0.0
    frame = bounds.to_frame()
    assert list(frame["gamma"]) == [1.0, 1.5, 2.5]


def test_the_interval_reads_each_side_curve(binary: Any) -> None:
    bounds = marginal_sensitivity_bounds(binary, 2.0, level=0.9)
    row = bounds.rows[0]
    # Each limit is the estimate's own interval rule about its end (the ATE of a binary
    # outcome reads the MOVER multiples), not a normal z on both sides.
    estimate = binary["ate"]
    lower = interval_reference(estimate, level=0.9, psi=row.lower, std_error=row.lower_std_error)
    upper = interval_reference(estimate, level=0.9, psi=row.upper, std_error=row.upper_std_error)
    assert row.lower_limit == pytest.approx(lower.lower, rel=1e-12)
    assert row.upper_limit == pytest.approx(upper.upper, rel=1e-12)
    # The ATE side curve is the difference of the arm side curves.
    data = binary.data
    nuisance = binary.repeats[0].nuisance
    g = nuisance.propensity.bounded(binary.config.g_bounds)
    y = np.asarray(data.outcome, dtype=float)
    a = np.asarray(data.treatment, dtype=float)
    up1 = _binary_side(y, a, g[:, 1], nuisance.outcome.arms[1.0], 2.0, True)
    low0 = _binary_side(y, 1 - a, g[:, 0], nuisance.outcome.arms[0.0], 2.0, False)
    assert row.upper == pytest.approx(up1.value - low0.value, rel=1e-12)
    # The side variance takes the bounded estimate's arm leverage multiplier (X151-F5).
    multiplier = estimate.variance / uncorrected_variance(estimate)
    se = np.sqrt(influence_variance(up1.curve - low0.curve) * multiplier)
    assert row.upper_std_error == pytest.approx(se, rel=1e-12)


def test_the_breakdown_reads_the_grid(binary: Any) -> None:
    bounds = marginal_sensitivity_bounds(binary, (1.0, 1.5, 2.0, 3.0, 6.0))
    assert bounds.limit_breakdown is not None
    assert bounds.breakdown is not None
    assert bounds.limit_breakdown <= bounds.breakdown
    arm = marginal_sensitivity_bounds(binary, (1.0, 2.0), estimand="ey1")
    assert arm.null is None and arm.breakdown is None


def test_a_drtmle_fit_is_bounded() -> None:
    fit = (
        DRTMLE(
            estimands=("ate", "ey1", "ey0"),
            **linear_drtmle(n_folds=5, outcome_learner=LogisticRegression(max_iter=1000)),
        )
        .fit(binary_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )
    bounds = marginal_sensitivity_bounds(fit, (1.0, 2.0))
    assert bounds.rows[1].lower < bounds.rows[0].lower


def test_clusters_enter_the_variance() -> None:
    frame = gaussian_frame(n=400, seed=5)
    rng = np.random.default_rng(6)
    cluster = np.repeat(np.arange(40), 10)
    shock = rng.normal(scale=2.0, size=40)[cluster]
    frame = frame.assign(cluster=cluster, Y=frame["Y"] + shock)
    clustered = gaussian_fit(frame, id="cluster")
    plain = gaussian_fit(frame)
    with_clusters = marginal_sensitivity_bounds(clustered, 1.5, estimand="ey1").rows[0]
    without = marginal_sensitivity_bounds(plain, 1.5, estimand="ey1").rows[0]
    # Mutation control: the i.i.d. variance misses the shared cluster shock.
    assert with_clusters.upper_std_error > 1.2 * without.upper_std_error
    reading = marginal_sensitivity_bounds(clustered, 1.5).rows[0].limit_reading
    assert reading is not None


def test_repeats_take_the_median_rule() -> None:
    fit = binary_fit(repeats=3, simultaneous=False)
    bounds = marginal_sensitivity_bounds(fit, 2.0, estimand="ey1")
    values, variances = [], []
    data = fit.data
    y = np.asarray(data.outcome, dtype=float)
    a = np.asarray(data.treatment, dtype=float)
    for repeat in fit.repeats:
        nuisance = repeat.nuisance
        g = nuisance.propensity.bounded(fit.config.g_bounds)
        side = _binary_side(y, a, g[:, 1], nuisance.outcome.arms[1.0], 2.0, True)
        values.append(side.value)
        variances.append(influence_variance(side.curve))
    centre = float(np.median(values))
    spread = float(np.median(np.asarray(variances) + (np.asarray(values) - centre) ** 2))
    # The median rule's variance takes the bounded estimate's arm leverage multiplier (X151-F5).
    multiplier = fit["ey1"].variance / uncorrected_variance(fit["ey1"])
    assert bounds.rows[0].upper == pytest.approx(centre, rel=1e-12)
    assert bounds.rows[0].upper_std_error == pytest.approx(np.sqrt(spread * multiplier), rel=1e-12)
    assert len(set(np.round(values, 12))) > 1


def test_the_default_learners_select_by_held_out_loss(gaussian: Any) -> None:
    bounds = marginal_sensitivity_bounds(gaussian, 2.0)
    assert set(bounds.quantile_learner) <= {"linear quantile", "boosted quantile"}
    assert set(bounds.pseudo_outcome_learner) <= {"linear", "boosted"}
    assert bounds.quantile_learner and bounds.pseudo_outcome_learner


def test_invalid_arguments_raise(binary: Any) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        marginal_sensitivity_bounds(binary, 0.5)
    with pytest.raises(ValueError, match="estimand"):
        marginal_sensitivity_bounds(binary, 2.0, estimand="ate[2 vs 0]")
    with pytest.raises(ValueError, match="level"):
        marginal_sensitivity_bounds(binary, 2.0, level=1.0)


# ---------------------------------------------------------------------------------------
# The limit reading


def covering_row(rule: str) -> VerdictEvidence:
    return VerdictEvidence(
        instrument=MSM_BOUND_INSTRUMENT,
        rule=rule,
        rung="L2",
        theory="test row",
        scope=CalibrationScope.unrestricted(),
        sentence="covered by the test row",
        exact=True,
    )


def test_every_test_fit_is_descriptive_on_the_shipped_registry(gaussian: Any, binary: Any) -> None:
    # The shipped SH rows need n >= 8,000 and five-fold cross-fitting; these fits have neither.
    shipped = {
        row.rule
        for row in interpretation.VERDICT_EVIDENCE
        if row.instrument == MSM_BOUND_INSTRUMENT
    }
    assert shipped == {"continuous", "binary"}
    for fit in (gaussian, binary):
        bounds = marginal_sensitivity_bounds(fit, 1.5)
        assert bounds.limit_descriptive
        (row,) = bounds.rows
        assert row.limit_reading is not None
        assert row.limit_reading.sentence.startswith(DESCRIPTIVE_SENTENCE)
        summary = bounds.summary(detail="full")
        assert "limits_descriptive" in summary.note_codes
        prefix = f"Evidence for the interval: {DESCRIPTIVE_SENTENCE}"
        assert any(line.startswith(prefix) for line in summary.section("Settings").lines)


@functools.cache
def _sh2_fit() -> Any:
    """A binary fit inside study SH's SH2 scope: n = 8,000, 20 covariates, five folds, GLMs."""
    rng = np.random.default_rng(176)
    n, p = 8000, 20
    w = rng.standard_normal((n, p))
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.5 * w[:, 0] - 0.3 * w[:, 1]))))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.9 + 0.5 * a + 0.4 * w[:, 2] - 0.3 * w[:, 3]))))
    columns = [f"W{j}" for j in range(p)]
    frame = pd.DataFrame(w, columns=columns).assign(A=a, Y=y.astype(float))
    glm = LogisticRegression(C=1e6, max_iter=2000)
    return (
        TMLE(outcome_learner=glm, treatment_learner=glm, n_folds=5, random_state=0)
        .fit(frame, outcome="Y", treatment="A", covariates=columns)
        .single()
    )


def test_the_study_licenses_gamma_only_up_to_the_measured_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """X176-F1: study SH measured Gamma = 1.5, so a larger Gamma reads descriptive by row.

    The fit lies inside the SH2 row's scope; without the row's cap on Gamma (the mutation
    control) every row reads licensed, which shows the cap alone makes the difference.
    """
    fit = _sh2_fit()
    grid = (1.0, 1.5, 1.5 + 1e-6, 2.0)
    bounds = marginal_sensitivity_bounds(fit, grid)
    assert [row.limit_licensed for row in bounds.rows] == [True, True, False, False]
    assert bounds.descriptive_gammas == grid[2:]
    assert bounds.limit_descriptive
    summary = bounds.summary()
    assert "limits_descriptive_gamma" in summary.note_codes
    text = summary.note("limits_descriptive_gamma").text
    assert "gamma 1.500001, 2: " in text
    assert "measured gamma up to 1.5 only" in text
    frame = bounds.to_frame()
    assert list(frame["limit_licensed"]) == [True, True, False, False]
    assert "limit_reading" not in frame.columns
    uncapped = tuple(
        dataclasses.replace(row, scope=dataclasses.replace(row.scope, strength_max=None))
        if row.instrument == MSM_BOUND_INSTRUMENT
        else row
        for row in interpretation.VERDICT_EVIDENCE
    )
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", uncapped)
    mutated = marginal_sensitivity_bounds(fit, grid)
    assert all(row.limit_licensed for row in mutated.rows)


@pytest.mark.parametrize(
    ("grid", "shown", "licensed"),
    [
        ((1.5, 1.500001), ["1.5", "1.500001"], [True, False]),
        ((1.500001, 1.5), ["1.5", "1.500001"], [True, False]),
        # Alone, the value still prints apart from the limit it lies above.
        ((1.500001,), ["1.500001"], [False]),
        ((1.5,), ["1.5"], [True]),
        # Within the licence's rounding tolerance the value is the limit, and prints as it.
        ((1.5 * (1.0 + 1e-10),), ["1.5"], [True]),
        ((1.0, 1.5, 2.0, 3.0), ["1", "1.5", "2", "3"], [True, True, False, False]),
    ],
)
def test_a_gamma_above_the_studied_one_prints_apart_from_it(
    grid: tuple[float, ...], shown: list[str], licensed: list[bool]
) -> None:
    """X304: the printed gamma agrees with the licence of its row, on every surface."""
    fit = _sh2_fit()
    bounds = marginal_sensitivity_bounds(fit, grid)
    assert bounds.studied_gamma == 1.5
    assert [row.limit_licensed for row in bounds.rows] == licensed
    summary = bounds.summary()
    assert [row[0].text for row in summary.tables[0].rows] == shown
    (note,) = [note for note in summary.notes if note.code.startswith("limits_")] or [None]
    if all(licensed):
        assert note is None
    else:
        # Also when no row is licensed: gamma is the only thing the study does not cover.
        assert note.code == "limits_descriptive_gamma"
        above = [text for text, inside in zip(shown, licensed, strict=True) if not inside]
        assert f"at gamma {', '.join(above)}: " in note.text
        assert "measured gamma up to 1.5 only" in note.text
    assert f"gamma {shown[0]} to {shown[-1]}" in repr(bounds)
    item = _marginal_item(bounds, fit)
    assert f"gamma={shown[-1]}:" in item.detail
    # Only the widest range holds its own upper end, so the breakdown is the last gamma.
    moved = dataclasses.replace(bounds, null=bounds.rows[-1].upper)
    assert moved.breakdown == bounds.rows[-1].gamma
    assert _marginal_item(moved, fit).detail.endswith(f"breakdown gamma {shown[-1]}")
    for row, text in zip(bounds.rows, shown, strict=True):
        if not row.limit_licensed:
            assert row.limit_reading is not None
            assert f"strength {text} (above 1.5)" in row.limit_reading.sentence


def test_a_fit_outside_the_study_on_another_axis_keeps_the_general_note(binary: Any) -> None:
    bounds = marginal_sensitivity_bounds(binary, (1.0, 1.5, 1.500001))
    assert bounds.studied_gamma is None
    codes = bounds.summary().note_codes
    assert "limits_descriptive" in codes
    assert "limits_descriptive_gamma" not in codes
    # Two values of one grid print apart on any fit.
    assert [row[0].text for row in bounds.summary().tables[0].rows] == ["1", "1.5", "1.500001"]


def test_one_row_prints_its_own_gamma_in_full(binary: Any) -> None:
    (row,) = marginal_sensitivity_bounds(binary, 1.500001).rows
    assert "gamma=1.500001" in repr(row)


def test_a_registered_row_licenses_exactly_its_rule(
    monkeypatch: pytest.MonkeyPatch, gaussian: Any, binary: Any
) -> None:
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        (*interpretation.VERDICT_EVIDENCE, covering_row("binary")),
    )
    assert not marginal_sensitivity_bounds(binary, 1.5).limit_descriptive
    assert marginal_sensitivity_bounds(gaussian, 1.5).limit_descriptive


def test_a_repeated_fit_reads_its_own_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # Study SH measured one cross-fitting draw, so the median rule names a rule of its own.
    fit = binary_fit(repeats=3, simultaneous=False)
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        (*interpretation.VERDICT_EVIDENCE, covering_row("binary")),
    )
    assert marginal_sensitivity_bounds(fit, 1.5, estimand="ey1").limit_descriptive
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        (*interpretation.VERDICT_EVIDENCE, covering_row("binary+repeats")),
    )
    assert not marginal_sensitivity_bounds(fit, 1.5, estimand="ey1").limit_descriptive


def test_a_continuous_row_covers_a_caller_quantile_learner(
    monkeypatch: pytest.MonkeyPatch, gaussian: Any
) -> None:
    """X129 PR 4: a caller's quantile learner reads the same row as the default learners.
    Nonzero witness: without the covering row both stay descriptive."""
    custom_learner = lambda tau: QuantileRegressor(quantile=tau, alpha=0.0, solver="highs")  # noqa: E731
    assert marginal_sensitivity_bounds(gaussian, 1.5).limit_descriptive
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        (*interpretation.VERDICT_EVIDENCE, covering_row("continuous")),
    )
    assert not marginal_sensitivity_bounds(gaussian, 1.5).limit_descriptive
    custom = marginal_sensitivity_bounds(gaussian, 1.5, quantile_learner=custom_learner)
    assert not custom.limit_descriptive


# ---------------------------------------------------------------------------------------
# Refusals


class Raising(LinearRegression):
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a refused request fitted a learner")


def refused_with(result: Any, reason: str, owner: str | None) -> None:
    refusal = marginal_bound_refusal(result)
    assert refusal is not None
    assert refusal.reason.value == reason
    assert refusal.roadmap == owner
    with pytest.raises(CapabilityError):
        marginal_sensitivity_bounds(
            result, 2.0, quantile_learner=lambda tau: Raising(), pseudo_outcome_learner=Raising()
        )


def test_an_adaptive_iptw_fit_is_redirected() -> None:
    from cleverly.estimators import AdaptiveIPTW

    # The redirection reads the method alone, so a linear reduced regression fitted in
    # sample shows it. The default Super Learner took six minutes and tested nothing more.
    fit = (
        AdaptiveIPTW(
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
        )
        .fit(binary_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )
    refused_with(fit, "api_redirection", None)


def test_a_natural_course_fit_is_refused() -> None:
    # The missing-outcome natural-course target never fits the treatment mechanism.
    from cleverly.datasets import make_missing_outcome_binary
    from tests.conftest import linear_in_sample

    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    fit = (
        TMLE(**linear_in_sample(estimands=("ey_obs",)))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )
    refused_with(fit, "different_estimand", None)


def refusal_frame(n: int = 300, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    z = rng.binomial(1, 1 / (1 + np.exp(-(w + a))))
    y = w + a + z + rng.normal(size=n)
    return pd.DataFrame(
        {
            "W1": w,
            "W2": rng.normal(size=n),
            "A": a,
            "Z": z,
            "Y": y,
            "V": rng.integers(0, 2, size=n),
            "D": (rng.random(n) < 0.8).astype(float),
            "DeltaA": (rng.random(n) < 0.8).astype(float),
        }
    )


def _linear(**overrides: Any) -> dict[str, Any]:
    return {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 0,
        "n_folds": 3,
        "q_bounds": (-12.0, 12.0),
        **overrides,
    }


def _composition(kind: str) -> Any:
    frame = refusal_frame()
    columns: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}
    settings = _linear()
    if kind == "intermediate":
        settings["intermediate_learner"] = LogisticRegression()
        columns["intermediate"] = "Z"
    elif kind == "missing_outcome":
        settings["missingness_learner"] = LogisticRegression()
        frame = frame.assign(Y=np.where(frame["D"] > 0, frame["Y"], np.nan))
        columns["delta"] = "D"
    elif kind == "missing_treatment":
        settings["missingness_learner"] = LogisticRegression()
        settings["cross_fit"] = False
        frame = frame.assign(A=np.where(frame["DeltaA"] > 0, frame["A"], np.nan))
        columns["treatment_delta"] = "DeltaA"
    elif kind == "strata":
        columns["strata"] = ["V"]
        columns["covariates"] = ["W1", "W2", "V"]
    elif kind == "incremental":
        settings["incremental"] = [Incremental(2.0)]
    fits = TMLE(**settings).fit(frame, **columns)
    # A controlled direct effect returns one result per level of the intermediate.
    return fits[0.0] if kind == "intermediate" else fits.single()


@pytest.mark.parametrize(
    ("kind", "reason", "owner"),
    [
        ("intermediate", "implementation_gap", "X87"),
        ("missing_treatment", "implementation_gap", "X87"),
        ("incremental", "different_estimand", None),
    ],
)
def test_each_composition_is_refused_before_a_fit(kind: str, reason: str, owner: str) -> None:
    refused_with(_composition(kind), reason, owner)


def test_a_declared_treatment_record_with_nothing_missing_is_bounded() -> None:
    """R1: the refusal reads a missing treatment, not a declared observation column."""
    frame = gaussian_frame().assign(DeltaA=1.0)
    fit = gaussian_fit(frame, missingness_learner=LogisticRegression(), treatment_delta="DeltaA")
    assert fit.data.treatment_observed is not None
    assert marginal_bound_refusal(fit) is None
    bounds = marginal_sensitivity_bounds(
        fit,
        (1.0, 1.5),
        quantile_learner=lambda tau: LinearRegression(),
        pseudo_outcome_learner=LinearRegression(),
    )
    assert len(bounds.rows) == 2


def test_a_fit_without_influence_curve_inference_is_refused() -> None:
    frame = gaussian_frame().assign(cluster=np.repeat([0, 1], 200))
    fit = gaussian_fit(frame, id="cluster", cross_fit=False)
    assert fit.inference_status != "influence_curve"
    refusal = marginal_bound_refusal(fit)
    assert refusal is not None
    refused_with(fit, "inference_gap", refusal.roadmap)


@pytest.mark.parametrize(("family", "owner"), [("longitudinal", "F16"), ("structural", None)])
def test_other_families_are_refused(family: str, owner: str) -> None:
    class Stub:
        assessment_family = family

    refusal = marginal_bound_refusal(Stub())
    assert refusal is not None and refusal.roadmap == owner


def test_the_module_names_one_owner() -> None:
    assert marginal_module._OWNER == "X87"
    assert marginal_module._PART_H2 == "X82"


def test_the_frame_follows_the_backend_of_the_fit() -> None:
    polars = pytest.importorskip("polars")
    fit = binary_fit(polars.from_pandas(binary_frame()))
    frame = marginal_sensitivity_bounds(fit, (1.0, 1.5)).to_frame()
    assert isinstance(frame, polars.DataFrame)
    assert frame["gamma"].to_list() == [1.0, 1.5]
    assert isinstance(marginal_sensitivity_bounds(binary_fit(), 1.5).to_frame(), pd.DataFrame)


# ---------------------------------------------------------------------------------------
# The default linear quantile learner solves the dual programme (X143, audit X176-F2)


def _quantile_law(n: int, p: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    y = x[:, : min(3, p)].sum(axis=1) + rng.standard_t(3, size=n)
    return x, y


def _check_loss(y: np.ndarray, q: np.ndarray, tau: float, w: np.ndarray) -> float:
    u = y - q
    return float(np.sum(w * np.maximum(tau * u, (tau - 1.0) * u)))


@pytest.mark.parametrize("tau", [0.2, 0.5, 2.0 / 3.0, 0.8])
@pytest.mark.parametrize("weighted", [False, True])
def test_the_dual_quantile_fit_is_the_primal_fit(tau: float, weighted: bool) -> None:
    """Coefficients equal scikit-learn's primal solve of the same unpenalized programme."""
    x, y = _quantile_law(600, 8, seed=int(tau * 100) + weighted)
    weights = None
    if weighted:
        weights = np.random.default_rng(4).uniform(0.2, 3.0, size=y.size)
        weights[:7] = 0.0
    ours = marginal_module._LinearQuantile(quantile=tau).fit(x, y, sample_weight=weights)
    primal = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(
        x, y, sample_weight=weights
    )
    assert ours.solver_ == "dual"
    assert ours.intercept_ == pytest.approx(primal.intercept_, abs=1e-8)
    np.testing.assert_allclose(ours.coef_, primal.coef_, atol=1e-8, rtol=0.0)
    np.testing.assert_allclose(ours.predict(x), primal.predict(x), atol=1e-8, rtol=0.0)
    # Nonzero witness: the fit is not the median's or a constant's.
    assert np.max(np.abs(ours.coef_)) > 0.5


def test_degenerate_designs_give_the_primal_predictions_or_loss() -> None:
    """A constant column and an exactly collinear pair take the primal route; ties in a
    five-valued outcome leave the optimum non-unique, and the check loss agrees."""
    x, y = _quantile_law(500, 5, seed=9)
    x[:, 3] = 1.0
    x[:, 4] = 2.0 * x[:, 0] - x[:, 1]
    ours = marginal_module._LinearQuantile(quantile=0.7).fit(x, y)
    primal = QuantileRegressor(quantile=0.7, alpha=0.0, solver="highs").fit(x, y)
    assert ours.solver_ == "primal"
    np.testing.assert_allclose(ours.predict(x), primal.predict(x), atol=1e-7, rtol=0.0)
    tied = np.round(np.clip(y, -2.0, 2.0))
    ours = marginal_module._LinearQuantile(quantile=0.6).fit(x[:, :3], tied)
    assert ours.solver_ == "dual"
    primal = QuantileRegressor(quantile=0.6, alpha=0.0, solver="highs").fit(x[:, :3], tied)
    ones = np.ones(tied.size)
    assert _check_loss(tied, ours.predict(x[:, :3]), 0.6, ones) == pytest.approx(
        _check_loss(tied, primal.predict(x[:, :3]), 0.6, ones), rel=1e-9
    )


def test_the_default_quantile_programme_has_one_row_per_coefficient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Work guard: the default candidate's programme has ``p + 1`` rows, not one per row.

    The primal programme scikit-learn builds has ``m`` equality rows and a basis of
    ``m x m``; its time grew as ``m^1.9`` (X176-F2).
    """
    import scipy.optimize

    shapes: list[tuple[int, int]] = []
    original = scipy.optimize.linprog

    def recording(*args: Any, **kwargs: Any) -> Any:
        shapes.append(np.shape(kwargs["A_eq"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "linprog", recording)
    x, y = _quantile_law(3000, 10, seed=2)
    learner = marginal_module._default_quantile_candidates(0.6, seed=0)["linear quantile"]
    learner.fit(x, y)
    assert shapes == [(11, 3000)]


def test_bounds_through_the_dual_fit_equal_bounds_through_the_primal_fit(
    gaussian: Any,
) -> None:
    """End to end: the same bounds and standard errors from either solve of the programme."""
    dual = marginal_sensitivity_bounds(
        gaussian, (1.5, 2.0), quantile_learner=lambda tau: marginal_module._LinearQuantile(tau)
    )
    primal = marginal_sensitivity_bounds(
        gaussian,
        (1.5, 2.0),
        quantile_learner=lambda tau: QuantileRegressor(quantile=tau, alpha=0.0, solver="highs"),
    )
    for ours, theirs in zip(dual.rows, primal.rows, strict=True):
        for name in (
            "lower",
            "upper",
            "lower_std_error",
            "upper_std_error",
            "lower_limit",
            "upper_limit",
        ):
            assert getattr(ours, name) == pytest.approx(getattr(theirs, name), abs=1e-8)
    assert dual.rows[-1].upper - dual.rows[-1].lower > 0.1


@pytest.mark.parametrize("noise", [1e-9, 1e-8, 0.0])
def test_a_nearly_collinear_design_falls_back_to_the_primal_solve(noise: float) -> None:
    """A column equal to another plus ``noise``: the dual's equality rows, met to the
    solver's tolerance, would move the coefficients (0.02 in predictions at 1e-9, with a
    higher check loss), so the fit solves the primal programme and equals scikit-learn's."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1600, 20))
    y = x @ rng.standard_normal(20) + rng.standard_normal(1600)
    near = np.column_stack((x, x[:, 0] + noise * np.random.default_rng(1).standard_normal(1600)))
    ours = marginal_module._LinearQuantile(quantile=0.6).fit(near, y)
    primal = QuantileRegressor(quantile=0.6, alpha=0.0, solver="highs").fit(near, y)
    assert ours.solver_ == "primal"
    np.testing.assert_allclose(ours.predict(near), primal.predict(near), atol=1e-8, rtol=0.0)
    # Nonzero witness: the well-conditioned design takes the dual route.
    assert marginal_module._LinearQuantile(quantile=0.6).fit(x, y).solver_ == "dual"


def test_a_failed_dual_certificate_falls_back_to_the_primal_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: a dual point that fails its certificate is not kept."""
    monkeypatch.setattr(marginal_module, "_dual_certified", lambda *args: False)
    x, y = _quantile_law(300, 4, seed=5)
    ours = marginal_module._LinearQuantile(quantile=0.4).fit(x, y)
    assert ours.solver_ == "primal"
    primal = QuantileRegressor(quantile=0.4, alpha=0.0, solver="highs").fit(x, y)
    np.testing.assert_allclose(ours.coef_, primal.coef_, atol=1e-12, rtol=0.0)


def test_the_certificate_alone_rejects_a_nearly_collinear_dual_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conditioning floor bypassed, the certificate still sends the fit to the
    primal solve: the suboptimal dual point has a component in the design's column space.

    Below the floor the Gram matrix is singular to working precision, so the projection is
    read 400 to 500 times too small here; it is still far above the tolerance. Production
    never computes it below the floor."""
    monkeypatch.setattr(marginal_module, "_well_conditioned", lambda gram: True)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1600, 20))
    y = x @ rng.standard_normal(20) + rng.standard_normal(1600)
    near = np.column_stack((x, x[:, 0] + 1e-9 * np.random.default_rng(1).standard_normal(1600)))
    for tau in (0.2, 0.6, 2.0 / 3.0):
        assert marginal_module._LinearQuantile(quantile=tau).fit(near, y).solver_ == "primal"
        assert marginal_module._LinearQuantile(quantile=tau).fit(x, y).solver_ == "dual"


def test_tiny_weights_give_the_unit_weight_fit() -> None:
    """The fit rescales the weights to a largest weight of one, so uniform weights of 1e-7
    give the unweighted fit (unscaled, the dual broke its bounds by 30 to 63 percent)."""
    x, y = _quantile_law(3000, 15, seed=3)
    tiny = marginal_module._LinearQuantile(quantile=0.6).fit(
        x, y, sample_weight=np.full(3000, 1e-7)
    )
    unit = marginal_module._LinearQuantile(quantile=0.6).fit(x, y)
    assert tiny.solver_ == unit.solver_ == "dual"
    np.testing.assert_allclose(tiny.predict(x), unit.predict(x), atol=1e-10, rtol=0.0)


def test_the_certificate_reads_the_bounds_and_the_gap() -> None:
    """Mutation controls: a dual point outside its bounds, and coefficients off the optimum,
    each fail the certificate that the solver's own answer passes."""
    from scipy.optimize import linprog

    x, y = _quantile_law(800, 6, seed=4)
    tau, weight = 0.7, np.ones(800)
    design = np.column_stack((np.ones(800), x))
    normalized, gram = marginal_module._normalized_gram(design)
    solved = linprog(
        -y,
        A_eq=design.T,
        b_eq=np.zeros(7),
        bounds=np.column_stack((-(1.0 - tau) * weight, tau * weight)),
        method="highs-ipm",
    )
    coefficients = -solved.eqlin.marginals

    def certified(dual: np.ndarray, beta: np.ndarray) -> bool:
        return marginal_module._dual_certified(normalized, gram, design, y, weight, tau, dual, beta)

    assert certified(solved.x, coefficients)
    assert not certified(1.5 * solved.x, coefficients)  # Z'(1.5 d) = 0, bounds broken
    moved = coefficients.copy()
    moved[1] += 1e-3
    assert not certified(solved.x, moved)


def test_a_zero_loss_fit_keeps_the_dual_route() -> None:
    """A constant outcome and an outcome exactly linear in the design have zero check loss;
    the gap is read against the outcome's spread there, so the exact dual fit is kept."""
    x, _ = _quantile_law(500, 4, seed=8)
    linear = 1.0 + x @ np.array([0.5, -1.0, 2.0, 0.0])
    fit = marginal_module._LinearQuantile(quantile=0.3).fit(x, linear)
    assert fit.solver_ == "dual"
    np.testing.assert_allclose(fit.predict(x), linear, atol=1e-8, rtol=0.0)
    constant = marginal_module._LinearQuantile(quantile=0.3).fit(x, np.full(500, 2.5))
    assert constant.solver_ == "dual"
    np.testing.assert_allclose(constant.predict(x), 2.5, atol=1e-8, rtol=0.0)


def test_the_default_candidates_give_the_baseline_bounds(
    gaussian: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through the default candidate set: the baseline set (scikit-learn's primal
    linear quantile and the same booster) gives the same bounds and standard errors."""
    candidate = marginal_sensitivity_bounds(gaussian, (1.5, 2.0))
    built = marginal_module._default_quantile_candidates

    def baseline(tau: float, seed: int) -> dict[str, Any]:
        candidates = built(tau, seed)
        candidates["linear quantile"] = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs")
        return candidates

    monkeypatch.setattr(marginal_module, "_default_quantile_candidates", baseline)
    reference = marginal_sensitivity_bounds(gaussian, (1.5, 2.0))
    for ours, theirs in zip(candidate.rows, reference.rows, strict=True):
        for name in ("lower", "upper", "lower_std_error", "upper_std_error"):
            assert getattr(ours, name) == pytest.approx(getattr(theirs, name), abs=1e-8)


def test_a_fit_with_no_positive_weight_says_so() -> None:
    x, y = _quantile_law(50, 2, seed=1)
    with pytest.raises(ValueError, match="positive weight"):
        marginal_module._LinearQuantile(quantile=0.5).fit(x, y, sample_weight=np.zeros(50))
