"""The blip projection's stack: the joint covariance, the shared split, weights and clusters.

B12-B14 of the X99 plan. B13: each node's split is the full split restricted; a node's
first-node fold fits, and the pre-node stage's fold-wise initial fits, do not read the outcomes
or the censoring of the fold they predict; and the pre-node stage's score is solved by one
pooled fluctuation on every row, which fold-local fluctuations would leave unsolved.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from cleverly.datasets import make_longitudinal
from cleverly.learners import GLM
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import BlipProjection, BlipProjectionResult
from cleverly.longitudinal import blip as module

from .. import discrete_law_blip as laws
from ._source_mutation import mutate
from .test_blip_projection_exact import EXACT, TREATMENT, _weight, curves, fit, reported, truth

# These checks read the first-order curve.
pytestmark = pytest.mark.usefixtures("first_order_projections")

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
        "_node_estimator",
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
            before = base._node_fits[base._node(declared.time)].msm_fits[0].fold_first
            after = moved._node_fits[moved._node(declared.time)].msm_fits[0].fold_first
            assert before is not None and after is not None
            np.testing.assert_allclose(after[k][training], before[k][training], rtol=0, atol=1e-12)
        # The witness that the change reached the fit at all.
        assert any(abs(moved[name].psi - base[name].psi) > 1e-6 for name in base.estimates)


def _weights(options: dict[str, Any]) -> dict[str, Any]:
    """The fit keywords of :func:`_fit_sample` that carry the observation weights."""
    return {"fit_options": options} if options else {}


#: Main-terms learners: a fit that read a held-out row through its weights would move.
_MAIN = {
    "outcome_learner": GLM(family="binomial", tol=1e-13),
    "pseudo_learner": GLM(family="gaussian", tol=1e-13),
    "treatment_learner": TREATMENT,
    "censoring_learner": TREATMENT,
}


def _q_fit(table: Any) -> BlipProjectionResult:
    """Law Q laid out three times, each copy one fold, with the main-terms learners."""
    law = laws.law_q()
    estimator = BlipProjection(
        list(law.features),
        features=laws.frame_features(law),
        weights=_weight(law),
        weights_kind="known",
        n_folds=3,
        simultaneous=False,
        tol=1e-12,
        **_MAIN,
    )
    estimator._frozen_folds = Folds(table["fold"].to_numpy(), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(table, weights="p", **laws.fit_columns(law))


def _changed(table: Any, k: int) -> Any:
    """Fold ``k``'s outcomes flipped, and its units with ``W = 1`` censored at node 1."""
    changed = table.copy()
    held = (changed["fold"] == k).to_numpy()
    observed = changed["Y"].notna().to_numpy()
    changed.loc[held & observed, "Y"] = 1.0 - changed.loc[held & observed, "Y"]
    leave = held & (changed["C1"] == 1.0).to_numpy() & (changed["W"] == 1.0).to_numpy()
    changed.loc[leave, "C1"] = 0.0
    changed.loc[leave, ["L2", "A2", "C2", "L3", "A3", "C3", "Y"]] = np.nan
    return changed


def _purity_breaks(table: Any, base: BlipProjectionResult) -> float:
    """The largest move of a fold's own initial fits on its training rows, over every fold."""
    worst = 0.0
    assignment = table["fold"].to_numpy()
    for k in range(3):
        moved = _q_fit(_changed(table, k))
        training = assignment != k
        for position, declared in enumerate(base.config.nodes):
            rows = module._rows_at(base.data, declared.time)
            shifted = module._rows_at(moved.data, declared.time)
            kept = training & rows & shifted
            before = base._node_fits[base._node(declared.time)].msm_fits[0].fold_first
            after = moved._node_fits[moved._node(declared.time)].msm_fits[0].fold_first
            assert before is not None and after is not None
            # Sub-panel positions of the training rows both fits hold.
            first = np.cumsum(rows)[kept] - 1
            second = np.cumsum(shifted)[kept] - 1
            gap = np.abs(after[k][second] - before[k][first])
            worst = max(worst, float(np.max(gap)))
            stage, other = base.prefix_fits[position], moved.prefix_fits[position]
            if stage is None:
                continue
            assert other is not None
            for s, (first, second) in enumerate(
                zip(stage.fold_initial, other.fold_initial, strict=True), start=1
            ):
                at_risk = training & module._rows_at(base.data, s) & module._rows_at(moved.data, s)
                gap = np.abs(second[k][at_risk] - first[k][at_risk])
                worst = max(worst, float(np.max(gap[:, ~stage.constant])))
        # The witness that the change reached the fit at all.
        assert any(abs(moved[name].psi - base[name].psi) > 1e-6 for name in base.estimates)
    return worst


def test_b13_the_pre_node_fold_fits_do_not_read_their_own_fold() -> None:
    """Fold ``k``'s outcomes and censoring changed: fold ``k``'s own initial fits stay put.

    The rows are law Q's, so their weights are not uniform, and every learner is an
    unpenalised GLM, which the renormalisation of a changed sub-panel's weights does not move.
    """
    table = laws.frame(laws.law_q(), copies=3)
    assert _purity_breaks(table, _q_fit(table)) < 1e-12


def test_b13_with_uniform_weights_the_pre_node_fold_fits_hold_for_a_penalised_learner() -> None:
    """Uniform weights, a lasso stage-B learner: fold ``k``'s pre-node fits stay put.

    A lasso fit at a fixed penalty is not affine-equivariant in its target, so a scale that
    read a held-out row would move it; each fold scales by its own training rows.
    """
    from sklearn.linear_model import Lasso

    frame = _censored_sample()
    settings: dict[str, Any] = {
        "censoring_learner": GLM(family="binomial"),
        "pseudo_learner": Lasso(alpha=0.01),
    }
    options = {"censoring": ["C1", "C2"]}
    base = _fit_sample(frame, fit_options=options, **settings)
    assignment = np.asarray(base.folds.assignment)
    for k in range(base.folds.n_folds):
        changed = frame.copy()
        held = assignment == k
        observed = changed["Y"].notna().to_numpy()
        changed.loc[held & observed, "Y"] = 1.0 - changed.loc[held & observed, "Y"]
        leave = held & (changed["C1"] == 1.0).to_numpy() & (changed["W1"] > 0.0).to_numpy()
        changed.loc[leave, "C1"] = 0.0
        changed.loc[leave, ["L2", "A2", "C2", "Y"]] = np.nan
        estimator = BlipProjection(
            features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=3,
            random_state=4,
            simultaneous=False,
            **settings,
        )
        estimator._frozen_folds = base.folds
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved = estimator.fit(changed, **COLUMNS, **options)
        before, after = base.prefix_fits[1], moved.prefix_fits[1]
        assert before is not None and after is not None
        training = ~held
        gap = np.abs(after.fold_initial[0][k][training] - before.fold_initial[0][k][training])
        assert float(np.max(gap[:, ~before.constant])) < 1e-12, k
        assert any(abs(moved[name].psi - base[name].psi) > 1e-6 for name in base.estimates)


def test_b13_a_held_out_extreme_leaves_the_fold_fits_of_a_penalised_learner() -> None:
    """A held-out row of fold ``k``'s target pushed far out: fold ``k``'s fits stay put.

    The pooled targeting range then moves, and a lasso fit scaled by it would move too.
    """
    from sklearn.linear_model import Lasso

    from cleverly.longitudinal import _prefix as prefix_module

    result = _fit_sample(
        _censored_sample(),
        censoring_learner=GLM(family="binomial"),
        pseudo_learner=GLM(family="gaussian"),
        fit_options={"censoring": ["C1", "C2"]},
    )
    stage = result.prefix_fits[1]
    assert stage is not None and result.retention is not None
    rows = module._rows_at(result.data, 2)
    targeted = stage.target[rows]
    folds = result.folds
    fold_targets = np.stack([targeted] * folds.n_folds)
    held = np.asarray(folds.assignment)[rows] == 0
    pushed = fold_targets.copy()
    pushed[0, held] = pushed[0, held] * 10.0 + 5.0

    def run(values: np.ndarray) -> Any:
        return prefix_module.target_prefix(
            result.data,
            folds,
            result.retention,
            targeted,
            values,
            rows,
            2,
            components=stage.components,
            learner=Lasso(alpha=0.01),
            alpha=result.estimator.alpha,
            max_iter=50,
            tol=1e-10,
        )

    base, moved = run(fold_targets), run(pushed)
    assert np.any(np.abs(moved.lower - base.lower) > 1e-3), "the pooled range did not move"
    training = np.asarray(folds.assignment) != 0
    gap = np.abs(moved.fold_initial[0][0][training] - base.fold_initial[0][0][training])
    assert float(np.max(gap[:, ~base.constant])) < 1e-12


def test_m18_kappa_in_the_stage_a_learners_reads_the_held_out_censoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rev 1's construction: the inverse retention in the learners' observation weights."""
    mutate(
        monkeypatch,
        module,
        module.BlipProjection,
        "_node_estimator",
        [
            (
                "        sub, rows = data.from_node(node.time)\n",
                "        sub, rows = data.from_node(node.time)\n"
                "        sub = replace(sub, weights=np.asarray(sub.weights) * weight)\n",
            )
        ],
    )
    table = laws.frame(laws.law_q(), copies=3)
    assert _purity_breaks(table, _q_fit(table)) > 1e-6


def test_m19_stage_b_regressed_from_the_targeted_values_reads_the_held_out_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rev 1's construction: every fold regresses the targeted stage-A value down."""
    original = module.target_prefix

    def pooled(
        data: Any,
        folds: Any,
        retention: Any,
        targeted: Any,
        fold_targets: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return original(
            data,
            folds,
            retention,
            targeted,
            np.broadcast_to(targeted, fold_targets.shape),
            *args,
            **kwargs,
        )

    monkeypatch.setattr(module, "target_prefix", pooled)
    table = laws.frame(laws.law_q(), copies=3)
    assert _purity_breaks(table, _q_fit(table)) > 1e-6


def _censored_sample(n: int = 600, seed: int = 3) -> Any:
    frame, _ = make_longitudinal(n=n, seed=seed, censoring=True)
    return frame


def test_b13_the_pre_node_score_is_pooled_and_fold_local_targeting_leaves_it_unsolved() -> None:
    """One fluctuation per node on every row solves the score; one per fold on its training
    rows, applied to the rows it predicts, does not."""
    from scipy.optimize import brentq

    frame = _censored_sample()
    result = _fit_sample(
        frame,
        n_folds=3,
        censoring_learner=GLM(family="binomial"),
        pseudo_learner=GLM(family="gaussian"),
        fit_options={"censoring": ["C1", "C2"]},
        tol=1e-12,
    )
    stage = result.prefix_fits[1]
    assert stage is not None and result.retention is not None
    (fluctuation,) = stage.nodes
    assert fluctuation is not None and fluctuation.converged
    data = result.data
    weights = np.asarray(data.weights, dtype=float)
    observed = np.asarray(data.uncensored_through(1), dtype=bool)
    loss = np.where(observed, weights / result.retention.through(1), 0.0)
    span = stage.upper - stage.lower
    goal = (stage.target - stage.lower) / span
    pooled = np.where(observed[:, None], stage.target - stage.targeted[0], 0.0)
    assert float(np.max(np.abs(loss @ pooled / data.n))) < 1e-8
    assignment = np.asarray(result.folds.assignment)
    local = np.array(stage.targeted[0])
    for k in range(result.folds.n_folds):
        start = np.clip((stage.fold_initial[0][k] - stage.lower) / span, 1e-3, 1 - 1e-3)
        logit = np.log(start / (1.0 - start))
        train = (assignment != k) & observed
        held = assignment == k
        for j in np.flatnonzero(~stage.constant):

            def score(
                epsilon: float, j: int = j, logit: np.ndarray = logit, train: np.ndarray = train
            ) -> float:
                moved = 1.0 / (1.0 + np.exp(-(logit[train, j] + epsilon)))
                return float(np.sum(loss[train] * (goal[train, j] - moved)))

            epsilon = brentq(score, -30.0, 30.0, xtol=1e-14)
            moved = 1.0 / (1.0 + np.exp(-(logit[held, j] + epsilon)))
            local[held, j] = stage.lower[j] + span[j] * moved
    residual = np.where(observed[:, None], stage.target - local, 0.0)
    assert float(np.max(np.abs(loss @ residual / data.n))) > 1e-4


def test_the_reports_carry_the_pre_node_stage() -> None:
    """Stage-B scores, clipped shares and the smallest retention reach the reports."""
    result = _fit_sample(
        _censored_sample(),
        censoring_learner=GLM(family="binomial"),
        pseudo_learner=GLM(family="gaussian"),
        fit_options={"censoring": ["C1", "C2"]},
    )
    stage = result.prefix_fits[1]
    assert result.prefix_fits[0] is None and stage is not None
    scores = result.score_report()
    pre = scores[scores["stage"] == "B"]
    assert set(pre["node"]) == {2} and set(pre["sub_node"]) == {1}
    active = [
        name for name, fixed in zip(stage.components, stage.constant, strict=True) if not fixed
    ]
    assert list(pre["term"]) == active
    np.testing.assert_allclose(pre["score"], stage.nodes[0].score, rtol=0, atol=0)
    assert bool(scores["passed"].all())
    record = result.nuisance_report()["node 2 (A2)"]["pre_node"]["s=1"]
    assert record["regressed"] == active and record["retention"] == "fitted"
    # Single GLMs record no Super Learner diagnostics.
    assert record["retention_learners"] == () and record["regression_learners"] == ()
    assert set(record["clipped_shares"]) == set(stage.components)
    assert result.nuisance_report()["node 1 (A1)"]["pre_node"] == {}
    support = result.support_report()
    rows = module._rows_at(result.data, 2)
    expected = float(np.min(result.retention.through(1)[rows]))
    assert support["node 2 (A2)"]["smallest_retention"] == expected
    assert "smallest_retention" not in support["node 1 (A1)"]


def _assessed(result: Any, operation: str) -> Any:
    report = result.assess()
    (item,) = [item for item in report.diagnostics.items if item.name == operation]
    return item


def test_the_assessment_reads_the_pre_node_stage() -> None:
    """The retention at the ``g_bounds`` floor warns on support; a failed pre-node Super
    Learner candidate warns on the nuisance models; otherwise both rows complete."""
    from sklearn.linear_model import LinearRegression

    from cleverly import SuperLearner

    class _Broken(LinearRegression):
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
            raise ValueError("this candidate always fails")

    settings: dict[str, Any] = {
        "censoring_learner": GLM(family="binomial"),
        "fit_options": {"censoring": ["C1", "C2"]},
    }
    plain = _fit_sample(_censored_sample(), pseudo_learner=GLM(family="gaussian"), **settings)
    assert plain.support_report()["node 2 (A2)"]["smallest_retention"] > 0.5
    assert _assessed(plain, "support").status.value != "warning"
    assert _assessed(plain, "nuisance_models").status.value != "warning"
    floored = _fit_sample(
        _censored_sample(),
        pseudo_learner=GLM(family="gaussian"),
        g_bounds=(0.6, 1.0),
        **settings,
    )
    assert floored.support_report()["node 2 (A2)"]["smallest_retention"] == 0.6
    item = _assessed(floored, "support")
    assert item.status.value == "warning" and "g_bounds floor" in item.detail
    broken = _fit_sample(
        _censored_sample(),
        pseudo_learner=SuperLearner(
            [LinearRegression(), _Broken()], task="regression", n_folds=2, random_state=0
        ),
        **settings,
    )
    record = broken.nuisance_report()["node 2 (A2)"]["pre_node"]["s=1"]
    assert record["regression_learners"]
    item = _assessed(broken, "nuisance_models")
    assert item.status.value == "warning" and "pre-node learners" in item.detail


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
