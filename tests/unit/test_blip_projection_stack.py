"""The blip projection's stack: the joint covariance, the shared split, weights and clusters.

B12-B14 of the X99 plan. B13 is its stage-A part: each node's split is the full split
restricted, and a node's first-node fold fits do not read the outcomes of the fold they
predict. The pre-node stage and its folds arrive with that stage.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.longitudinal import BlipProjection
from cleverly.longitudinal import blip as module

from .. import discrete_law_blip as laws
from ._source_mutation import mutate
from .test_blip_projection_exact import EXACT, curves, fit, reported, truth

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


def _sample(n: int = 400, seed: int = 3) -> Any:
    frame, _ = make_longitudinal(n=n, seed=seed, censoring=False)
    return frame


def _fit_sample(frame: Any, *, fit_options: dict[str, Any] | None = None, **settings: Any) -> Any:
    options: dict[str, Any] = {
        "features": {2: ["L2"]},
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 3,
        "random_state": 4,
        "simultaneous": False,
        **settings,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(**options).fit(frame, **COLUMNS, **(fit_options or {}))


# ----------------------------------------------------------------------- B12, the stack


def _law_covariance(law: laws.Law, result: Any) -> np.ndarray:
    """The joint covariance the rows' curves imply: the law's curve times each row's weight."""
    weights = np.asarray(result.data.weights)
    stacked = np.hstack([laws.eif(law, node) for node in law.features]) * weights[:, None]
    return _spread(stacked)


def _spread(stacked: np.ndarray) -> np.ndarray:
    """The covariance of the mean of the stacked curves, as the estimates report it."""
    n = stacked.shape[0]
    centred = stacked - stacked.mean(axis=0)
    return centred.T @ centred / (n * (n - 1))


def test_b12_the_covariance_is_the_stacked_curves_and_crosses_the_nodes() -> None:
    law = laws.law_p()
    result = fit(law)
    stacked = np.column_stack([estimate.influence_curve for estimate in result.values()])
    np.testing.assert_allclose(result.covariance(), _spread(stacked), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(result.covariance(), _law_covariance(law, result), atol=1e-12)
    # The node-1 and node-2 coefficients are correlated on P, so the stack is not two fits.
    p = laws.probabilities(law)
    first, second = laws.eif(law, 1), laws.eif(law, 2)
    cross = (first * p[:, None]).T @ second
    scale = np.sqrt(np.outer((p[:, None] * first**2).sum(0), (p[:, None] * second**2).sum(0)))
    assert np.max(np.abs(cross / scale)) >= 0.05


def test_b12_a_block_diagonal_covariance_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: node blocks computed apart drop the cross-node covariance."""
    law = laws.law_p()
    result = fit(law)
    shipped = module.estimate_covariance

    def block_diagonal(estimates: Any, names: Any = None, *, cluster: Any = None) -> np.ndarray:
        chosen = list(estimates) if names is None else list(names)
        matrix = np.array(shipped(estimates, chosen, cluster=cluster))
        node = [name.split("[")[1].split(":")[0] for name in chosen]
        apart = np.not_equal.outer(np.array(node), np.array(node))
        matrix[apart] = 0.0
        return matrix

    monkeypatch.setattr(module, "estimate_covariance", block_diagonal)
    gap = np.max(np.abs(result.covariance() - _law_covariance(law, result)))
    assert gap > 1e-6


# ----------------------------------------------------------- B13, the split and its purity


def test_b13_each_node_split_is_the_full_split_restricted() -> None:
    frame = _sample()
    result = _fit_sample(frame)
    for declared in result.config.nodes:
        rows = module._rows_at(result.data, declared.time)
        inner = result.node_fit(declared.time).folds
        np.testing.assert_array_equal(inner.assignment, result.folds.assignment[rows])


def test_b13_a_fresh_inner_draw_is_not_the_restriction(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_fit_node",
        [
            (
                "inner._frozen_folds = (restricted,)\n        inner._frozen_seeds = (seed,)",
                "inner._frozen_folds = None\n        inner._frozen_seeds = (seed + 1,)",
            )
        ],
    )
    result = _fit_sample(_sample(), random_state=5)
    inner = result.node_fit(1).folds
    assert not np.array_equal(inner.assignment, result.folds.assignment)


@pytest.mark.parametrize("weighted", [False, True], ids=["uniform", "observation weights"])
def test_b13_a_fold_first_fit_does_not_read_its_own_fold(weighted: bool) -> None:
    """Changing fold ``k``'s outcomes leaves fold ``k``'s first-node fit on its training rows.

    With non-uniform observation weights the learners are unpenalised GLMs, which the
    weight renormalisation of the changed panel does not move.
    """
    frame = _sample()
    if weighted:
        frame = frame.assign(v=1.0 + 0.5 * (frame["W2"].to_numpy(dtype=float) > 0.0))
    options = {"weights": "v"} if weighted else {}
    base = _fit_sample(frame, **_weights(options))
    assignment = base.folds.assignment
    for k in range(base.folds.n_folds):
        changed = frame.copy()
        held = assignment == k
        changed.loc[held, "Y"] = 1.0 - changed.loc[held, "Y"]
        estimator = BlipProjection(
            features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=3,
            random_state=4,
            simultaneous=False,
        )
        estimator._frozen_folds = base.folds
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved = estimator.fit(changed, **COLUMNS, **options)
        for declared in base.config.nodes:
            rows = module._rows_at(base.data, declared.time)
            training = ~held[rows]
            before = base.node_fit(declared.time).msm_fits[0].fold_first
            after = moved.node_fit(declared.time).msm_fits[0].fold_first
            assert before is not None and after is not None
            np.testing.assert_allclose(after[k][training], before[k][training], rtol=0, atol=1e-12)
        # The witness that the change reached the fit at all.
        assert any(abs(moved[name].psi - base[name].psi) > 1e-6 for name in base.estimates)


def _weights(options: dict[str, Any]) -> dict[str, Any]:
    """The fit keywords of :func:`_fit_sample` that carry the observation weights."""
    return {"fit_options": options} if options else {}


# --------------------------------------------------------------- B14, weights and clusters


def test_b14_observation_weights_tilt_the_law() -> None:
    law = laws.law_p()
    observation = np.asarray(
        [1.0 + 0.8 * path["W"] + 0.4 * path.get("L2", 0.0) for path, _ in law.support]
    )
    result = fit(law, observation=observation)
    tilted = laws.tilted(law, observation)
    for node in law.features:
        np.testing.assert_allclose(
            reported(result, node), truth(law, node, probs=tilted), rtol=0, atol=EXACT
        )
        np.testing.assert_allclose(
            curves(result, node), laws.eif(law, node, base=tilted), rtol=0, atol=1e-10
        )


def test_b14_the_variance_sums_the_curve_within_clusters() -> None:
    """Each unit four times in one cluster: the cluster sums carry the shared effect."""
    frame = _sample(n=200)
    copies = frame.loc[frame.index.repeat(4)].reset_index(drop=True)
    copies["cluster"] = np.repeat(np.arange(len(frame)), 4)
    grouped = _fit_sample(copies, n_folds=2, fit_options={"id": "cluster"})
    for name, estimate in grouped.items():
        curve = estimate.influence_curve
        sums = np.bincount(copies["cluster"].to_numpy(), weights=curve)
        n, clusters = curve.shape[0], sums.shape[0]
        # The shipped cluster rule: G times the centred variance of the cluster sums, over n^2.
        expected = np.sqrt(clusters * np.var(sums, ddof=1)) / n
        np.testing.assert_allclose(estimate.std_error, expected, rtol=1e-10, atol=0)
        naive = np.sqrt(np.sum(curve**2)) / n
        assert estimate.std_error > 1.1 * naive, name
