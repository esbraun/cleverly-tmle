"""A continuous MSM's node arrays: lazy node arms, the compact layout and the row tiles (X142 9z).

The fit holds the initial node predictions per fold and forms everything else a row tile at a
time (``cleverly.fluctuation.node_arms``), and it stores a row-constant design or weight once
(:func:`cleverly.msm.msm_layout`).  Sums over rows are then added tile by tile, so only their
last digits can move: a fit cut into many tiles agrees with the same fit read as one tile at
relative 1e-12, which the tests below check over the solvers, links and layouts.
"""

from __future__ import annotations

import pickle
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.fluctuation.node_arms as node_arms
from cleverly.estimators import TMLE
from cleverly.fluctuation.node_arms import NodeArms, is_lazy
from cleverly.msm import MSM, MSMSet, msm_layout


def _frame(n: int, strata: int = 1, binary: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    w = rng.normal(size=(n, 3))
    v = rng.integers(0, strata, size=n)
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    mean = 0.4 * a + 0.3 * w.sum(axis=1) + 0.2 * v
    y = (
        rng.binomial(1, 1.0 / (1.0 + np.exp(-mean))).astype(float)
        if binary
        else mean + rng.normal(size=n)
    )
    return pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "W2": w[:, 2], "V": v, "A": a, "Y": y})


class _DoseWeight:
    """A known weight of the dose and ``W1``, so the weights vary by row."""

    def __call__(self, dose: Any, frame: Any) -> np.ndarray:
        return 1.0 + 0.1 * np.asarray(dose, dtype=float) ** 2 + 0.05 * np.abs(frame["W1"])


#: (model options, estimator options, strata, binary outcome)
_CASES: dict[str, tuple[dict[str, Any], dict[str, Any], int, bool]] = {
    "in sample, linear": ({}, {"cross_fit": False, "fluctuation": "linear"}, 1, False),
    "cross-fitted, logistic, modifiers": ({"modifiers": ("W1",)}, {}, 1, False),
    "logit link, binary outcome": ({"link": "logit"}, {}, 1, True),
    "strata": ({"modifiers": ("W2",)}, {}, 3, False),
    "fold-wise": ({}, {"cross_fit": True, "targeting_scheme": "fold"}, 1, False),
    "weight function": ({"weights": _DoseWeight(), "weights_kind": "known"}, {}, 1, False),
    "one-step": ({}, {"targeting": "one_step"}, 1, False),
}


def _fit(case: str, n: int = 700) -> Any:
    declared, options, strata, binary = _CASES[case]
    frame = _frame(n, strata, binary)
    model = MSM.linear(doses=(-1.0, 1.0), **declared)
    estimator = TMLE(
        msm=model,
        outcome_learner=LogisticRegression(max_iter=1000) if binary else LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        q_bounds=None if binary else (-30.0, 30.0),
        random_state=0,
        **options,
    )
    covariates = ["W0", "W1", "W2", *(["V"] if strata > 1 else [])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            treatment_kind="continuous",
            covariates=covariates,
            **({"strata": ["V"]} if strata > 1 else {}),
        ).single()


@pytest.mark.parametrize("case", list(_CASES))
def test_many_tiles_agree_with_one_tile(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Estimates and variances at relative 1e-12, influence curves at 1e-12 of their scale."""
    monkeypatch.setattr(node_arms, "TILE_BYTES", 2**40)
    whole = _fit(case)
    monkeypatch.setattr(node_arms, "TILE_BYTES", 2**17)
    assert node_arms.tile_rows(whole.nuisance.msm.n_arms, 3) < whole.data.n // 20
    tiled = _fit(case)
    assert list(whole) == list(tiled)
    for name in whole:
        one, many = whole[name], tiled[name]
        np.testing.assert_allclose(many.psi, one.psi, rtol=1e-12, atol=1e-14, err_msg=name)
        np.testing.assert_allclose(
            many.variance, one.variance, rtol=1e-12, atol=1e-28, err_msg=name
        )
        # An influence curve's entries are sums of order-one terms that can cancel to zero,
        # so its tolerance is relative to the curve's scale.
        scale = float(np.max(np.abs(one.influence_curve)))
        np.testing.assert_allclose(
            many.influence_curve, one.influence_curve, rtol=0, atol=1e-12 * scale, err_msg=name
        )


def test_node_arms_refuse_a_full_length_read() -> None:
    """Indexing an arm, or reading every value, would build the ``(n, K)`` copy."""
    arms = NodeArms.from_matrix((0.0, 1.0, 2.0), np.arange(12.0).reshape(4, 3))
    assert is_lazy(arms) and list(arms) == [0.0, 1.0, 2.0] and len(arms) == 3
    for read in (lambda: arms[0.0], lambda: list(arms.values()), lambda: list(arms.items())):
        with pytest.raises(TypeError, match=r"read a row tile at a time"):
            read()
    np.testing.assert_array_equal(arms.tile(np.array([1, 3])), [[3.0, 4.0, 5.0], [9.0, 10.0, 11.0]])


def test_the_layout_is_read_from_the_declaration() -> None:
    def written(dose: Any, frame: Any) -> np.ndarray:
        return np.column_stack([np.ones(len(frame)), np.full(len(frame), float(dose))])

    assert msm_layout(MSM.linear(doses=(0.0, 1.0))) == (False, False)
    assert msm_layout(MSM.linear(doses=(0.0, 1.0), modifiers=("W1",))) == (True, False)
    weighted = MSM.linear(doses=(0.0, 1.0), weights=_DoseWeight(), weights_kind="known")
    assert msm_layout(weighted) == (False, True)
    function = MSM(design=written, terms=("(intercept)", "a"), design_kind="known", doses=(0, 1))
    assert msm_layout(function) == (True, False)


class _LastRowMoves:
    """``MSM.linear``'s design on every row but the last, where the dose column doubles."""

    def __call__(self, dose: Any, frame: Any) -> np.ndarray:
        column = np.broadcast_to(np.asarray(dose, dtype=float), (len(frame),)).copy()
        column[-1] *= 2.0
        return np.column_stack([np.ones(len(frame)), column])


def test_a_written_design_is_never_stored_as_one_row() -> None:
    """Witness: a design that differs on its last row only keeps that row.

    Stored as its first row (the compact layout), the last row would read ``MSM.linear``'s
    design and the coefficients would equal the linear model's.
    """
    frame = _frame(400)

    def fit(model: MSM) -> Any:
        estimator = TMLE(
            msm=model,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            q_bounds=(-30.0, 30.0),
            cross_fit=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(
                frame,
                outcome="Y",
                treatment="A",
                treatment_kind="continuous",
                covariates=["W0", "W1", "W2"],
            ).single()

    linear = fit(MSM.linear(doses=(-1.0, 1.0)))
    written = MSM(
        design=_LastRowMoves(), terms=("(intercept)", "a"), design_kind="known", doses=(-1, 1)
    )
    moved = fit(written)
    assert np.ndim(linear.nuisance.msm.design) == 2
    assert np.ndim(moved.nuisance.msm.design) == 3
    assert abs(moved["msm[a]"].psi - linear["msm[a]"].psi) > 1e-6


def test_a_compact_working_model_pickles_as_it_was() -> None:
    result = _fit("in sample, linear", n=300)
    msm = result.nuisance.msm
    assert isinstance(msm, MSMSet) and np.ndim(msm.design) == 2 and msm.n == 300
    loaded = pickle.loads(pickle.dumps(msm))
    assert loaded.n == msm.n and loaded.n_rows == msm.n_rows
    np.testing.assert_array_equal(loaded.design, msm.design)
    np.testing.assert_array_equal(loaded.weights_tile(np.arange(5)), msm.weights_tile(np.arange(5)))
    again = pickle.loads(pickle.dumps(result))
    assert again["msm[a]"].psi == result["msm[a]"].psi
