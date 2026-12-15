"""The point truncation curve's explicit grid: pairs, repeated entries and an empty grid."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.sensitivity import truncation_curve


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=(2, n))
    g = 1.0 / (1.0 + np.exp(-(2.2 * w1 - 1.0 * w2)))  # weak overlap, so the bounds move units
    a = (rng.random(n) < g).astype(float)
    y = 1.0 + a + w1 + 0.5 * w2 + rng.normal(size=n)
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y})


def _fit(frame: pd.DataFrame, g_bounds) -> object:
    return (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            n_folds=2,
            g_bounds=g_bounds,
            q_bounds=(-30.0, 30.0),
            estimands=("ate",),
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@pytest.fixture(scope="module")
def fitted():
    frame = _frame()
    return frame, _fit(frame, (0.01, 0.99))


def test_an_asymmetric_pair_is_one_row_equal_to_a_fit_at_that_pair(fitted) -> None:
    frame, result = fitted
    pair = (0.03, 0.9)
    curve = truncation_curve(result, bounds=[pair])
    assert len(curve) == 1
    row = curve.iloc[0]
    assert (float(row["bound"]), float(row["upper_bound"])) == pair
    # Witness: the upper bound is not 1 - lower, so a curve that read only the lower bound
    # (the scalar shorthand) would differ from a fit at the pair itself.
    symmetric = truncation_curve(result, bounds=[pair[0]]).iloc[0]
    assert float(symmetric["upper_bound"]) == pytest.approx(1.0 - pair[0])
    refit = _fit(frame, pair)
    assert float(row["psi"]) == pytest.approx(refit.estimates["ate"].psi, rel=0, abs=1e-10)
    assert float(row["psi"]) != pytest.approx(float(symmetric["psi"]), rel=0, abs=1e-8)


def test_a_repeated_entry_is_evaluated_once(fitted) -> None:
    _, result = fitted
    curve = truncation_curve(result, bounds=[0.05, 0.02, 0.05, (0.05, 0.95), (0.02, 0.98)])
    pairs = list(zip(curve["bound"].astype(float), curve["upper_bound"].astype(float), strict=True))
    assert pairs == sorted(set(pairs))
    assert len(pairs) == 2


@pytest.mark.parametrize(
    "bounds, words",
    [
        ([], "bounds is empty"),
        ([(0.5, 0.4)], "0 < lower < upper < 1"),
        ([(0.0, 0.9)], "0 < lower < upper < 1"),
        ([(0.1, 0.5, 0.9)], "0 < lower < upper < 1"),
        (["0.1"], "a number or a (lower, upper) pair"),
        ([0.6], "(0, 0.5)"),
        ([float("nan")], "(0, 0.5)"),
    ],
)
def test_a_bad_grid_is_refused_naming_the_entry(fitted, bounds, words) -> None:
    _, result = fitted
    with pytest.raises(ValueError, match=re.escape(words)):
        truncation_curve(result, bounds=bounds)


def test_the_empty_grid_is_refused_on_the_facade_too(fitted) -> None:
    _, result = fitted
    with pytest.raises(ValueError, match="bounds is empty"):
        result.diagnostics.truncation_curve(bounds=[])
