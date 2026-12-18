"""`DoseSecondOrder` writes its features into one array and scales them in place (X142 part F).

The fit must stay the same, bit for bit, as the stacked features it replaced: the same values,
the same memory order (the scaler's sums run in memory order), the same coefficients and the
same probabilities.  The stacked builder is kept here as the oracle.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.learners.library import DoseSecondOrder, logistic_regression


def _stacked(model: DoseSecondOrder, X: Any) -> np.ndarray:
    """The features as the builder before part F made them: every block, then ``np.hstack``."""
    x = np.asarray(X, dtype=float)
    dose = list(model.dose_columns)
    a = x[:, dose] - model.dose_mean_
    rest = [j for j in range(x.shape[1]) if j not in set(dose)]
    h = x[:, rest]
    owned = [
        set(model.atom_columns[k]) if k < len(model.atom_columns) else set()
        for k in range(len(dose))
    ]
    parts = [a, a**2]
    for j in range(a.shape[1]):
        for k in range(j + 1, a.shape[1]):
            parts.append(a[:, [j]] * a[:, [k]])
    parts.append(h)
    for j in range(a.shape[1]):
        keep = [m for m, column in enumerate(rest) if column not in owned[j]]
        if keep:
            parts.append(a[:, [j]] * h[:, keep])
            parts.append(a[:, [j]] ** 2 * h[:, keep])
    return np.hstack(parts)


def _design(n: int, p: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    if p > 2:
        x[:, -1] = rng.random(n) < 0.4  # an indicator column, used as an atom below
    return x


#: (n, p, dose_columns, atom_columns, layout): the shapes review 2 found to differ in the
#: stacked layout (C for p = 2 with one covariate, for all-owned histories and for a dose-only
#: x; F otherwise), plus a dose in the last column and one row.
CASES = [
    (200, 6, (0,), (), "C"),
    (200, 6, (0,), (), "F"),
    (200, 6, (0,), (), "frame"),
    (200, 6, (0, 1), (), "C"),
    (200, 6, (0, 1), ((5,), ()), "C"),
    (200, 6, (5,), (), "C"),
    (200, 2, (0,), (), "C"),
    (200, 2, (0,), ((1,),), "C"),
    (200, 2, (0, 1), (), "C"),
    (200, 1, (0,), (), "C"),
    (1, 6, (0,), (), "C"),
    (1, 6, (0, 1), (), "F"),
    (0, 6, (0,), (), "C"),
    (200, 6, (0, 1, 2), ((5,),), "F"),
    (200, 6, (0,), (), "strided"),
    (200, 6, (0,), (), "mixed"),
]


def _input(x: np.ndarray, layout: str) -> Any:
    if layout == "F":
        return np.asfortranarray(x)
    if layout == "frame":
        return pd.DataFrame(x)
    if layout == "strided":
        return np.repeat(x, 2, axis=1)[:, ::2]
    if layout == "mixed":
        frame = pd.DataFrame(x)
        frame[4] = np.round(frame[4] * 10).astype(int)
        frame[5] = frame[5] > 0
        return frame
    return np.ascontiguousarray(x)


@pytest.mark.parametrize(("n", "p", "dose", "atoms", "layout"), CASES)
def test_the_features_equal_the_stacked_blocks_in_value_and_layout(
    n: int, p: int, dose: tuple[int, ...], atoms: tuple[tuple[int, ...], ...], layout: str
) -> None:
    x = _input(_design(max(n, 2), p, 1)[:n], layout)
    model = DoseSecondOrder(dose_columns=dose, atom_columns=atoms)
    design = np.asarray(x, dtype=float)
    model.dose_mean_ = design[:, list(dose)].mean(axis=0) if n else np.zeros(len(dose))
    expected = _stacked(model, x)
    got = model._features(x)
    assert np.array_equal(got, expected)
    assert got.flags.c_contiguous == expected.flags.c_contiguous
    assert got.flags.f_contiguous == expected.flags.f_contiguous


def _stacked_fit(model: DoseSecondOrder, x: np.ndarray, y: np.ndarray, weight: Any) -> Pipeline:
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", logistic_regression(C=model.C, max_iter=model.max_iter)),
        ]
    )
    return pipeline.fit(_stacked(model, x), y, model__sample_weight=weight)


@pytest.mark.parametrize("dose", [(0,), (0, 1)])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_the_fit_and_probabilities_are_bit_identical(
    dose: tuple[int, ...], weighted: bool, layout: str
) -> None:
    rng = np.random.default_rng(3)
    x = _input(_design(2_000, 8, 2), layout)
    y = (rng.random(2_000) < 1.0 / (1.0 + np.exp(-x[:, 0] - 0.5 * x[:, 0] ** 2 * x[:, 2]))).astype(
        int
    )
    weight = rng.uniform(0.5, 2.0, 2_000) if weighted else None
    model = DoseSecondOrder(dose_columns=dose, atom_columns=((7,),), C=1.0).fit(x, y, weight)
    reference = _stacked_fit(model, x, y, weight)
    fitted = model.model_.named_steps
    assert np.array_equal(fitted["scale"].mean_, reference.named_steps["scale"].mean_)
    assert np.array_equal(fitted["scale"].scale_, reference.named_steps["scale"].scale_)
    assert np.array_equal(fitted["model"].coef_, reference.named_steps["model"].coef_)
    assert np.array_equal(fitted["model"].intercept_, reference.named_steps["model"].intercept_)
    fresh = _input(_design(300, 8, 9), layout)
    assert np.array_equal(
        model.predict_proba(fresh), reference.predict_proba(_stacked(model, fresh))
    )


def test_neither_fit_nor_predict_changes_the_callers_design() -> None:
    x = _design(500, 6, 4)
    y = (np.random.default_rng(5).random(500) < 0.5).astype(int)
    before = x.copy()
    model = DoseSecondOrder().fit(x, y)
    model.predict_proba(x)
    assert np.array_equal(x, before)
