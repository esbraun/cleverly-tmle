"""A learned regimen at more than two nodes (X11 part (b2)(1)).

``LTMLE(regimens=LearnedRegimen())`` learns each fold's rule sequence by backward plug-in
Q-learning stratified by the arm prefix below the last node (:mod:`cleverly.longitudinal.learned`),
then runs the shipped cross-fitted recursion and one pooled fluctuation per node.  These are the
witnesses at three nodes and a four-node smoke; the two-node witnesses are in
``tests/unit/test_longitudinal_learned_regimen.py``.

=======  =====================================================================================
claim    what fails it
=======  =====================================================================================
W-K-L4   each fold's blip of every arm prefix at every node, and every rule code, equal a
         scikit-learn longhand (``tests/studies/_learned_regimen_k.py``), at three and four
         nodes; premises: every node treats inside (0.15, 0.85) in every fold, and node 3's
         blips differ in sign between the prefixes that flip only ``a1`` and only ``a2``
W-K1     rules stubbed to a known triple give the ``DynamicRegimen(rule_kind="known")`` fit bit
         for bit
W-K1b    each held-out row's initial at each node is its own fold's recursion under its triple
W-K1c    with a different known triple in each fold, a longhand of the three pooled logistic
         fluctuations gives the targeted values, the estimate and the curve to 1e-8; a
         per-fold intercept (mutation) moves them
W-K3     each node's pooled score is solved at each row's rule; fold 0's rule in the clever
         covariate (mutation) leaves a declared score
W-K4     each earlier rule reads the learned later rules: treat-all above node k moves node k's
         rule; node 3's code read at the prefix that flips only ``a1`` or only ``a2`` differs
W-K5     the variance is the stacked curve's second moment centred at the pooled estimate
W-K6     a validation outcome moves no rule of its fold
W-K7     the record: shapes, shares, gaps and disagreement by hand, the summary line, storage
W-K8     ties assign the lower arm at every node
W-K9     a last-node stratum no training row of a fold took refuses before any learner
W-K10    one node refuses; the setting refusals run at three nodes
support  the learned value reads experimental at both three and four nodes
=======  =====================================================================================
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, LongitudinalError, RefusalReason
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    LTMLE,
    DynamicRegimen,
    LearnedRegimen,
    LongitudinalResult,
    Regimen,
    estimator,
    learned,
)
from cleverly.longitudinal.learned import LearnedRules, learned_plan
from cleverly.longitudinal.sequential import (
    _FILLER,
    _fit_node_regression,
    _single_arm_predictions,
    fit_mechanism,
    seed_carried,
    untargeted_recursion,
)
from cleverly.utils.phases import phase
from tests.studies._learned_regimen_k import Longhand, q_learning
from tests.unit import test_longitudinal_learned_regimen as two_node

LABEL = "ey_regimen[learned regimen]"
TREATMENT = ["A1", "A2", "A3"]
CENSORING = ["C1", "C2", "C3"]
HISTORY = [["W1", "W2"], ["W1", "W2", "L2"], ["W1", "W2", "L2", "L3"]]
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": TREATMENT,
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"], ["L3"]],
    "censoring": CENSORING,
}
FOUR: dict[str, Any] = {
    **COLUMNS,
    "treatment": [*TREATMENT, "A4"],
    "time_varying": [[], ["L2"], ["L3"], ["L4"]],
    "censoring": [*CENSORING, "C4"],
}
N, FOLDS = 1500, 3


def logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


def settings(**overrides: Any) -> dict[str, Any]:
    return {
        "n_folds": FOLDS,
        "random_state": 0,
        "outcome_learner": logistic(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": logistic(),
        "censoring_learner": logistic(),
        **overrides,
    }


def panel(n: int = N, seed: int = 1, *, four: bool = False) -> pd.DataFrame:
    """Three nodes (four with ``four``), a binary treatment and censoring after each node.

    The node-3 effect has the sign of ``1.5 L3 - 0.6 A2 + 0.5 A1``, so the node-3 rule reads
    both bits of its prefix, the node-2 effect that of ``1.2 L2 - 0.5 A1 + 0.6`` and the node-1
    effect moves with ``W1``.  Every node's rule treats a share inside (0.15, 0.85), and each
    earlier rule depends on the later ones through ``L2`` and ``L3``.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a1 = rng.binomial(1, expit(0.3 * w1 - 0.2 * w2)).astype(float)
    c1 = rng.binomial(1, expit(2.5 + 0.3 * w1)).astype(float)
    l2 = 0.5 * w1 - 0.6 * a1 + rng.normal(size=n)
    a2 = rng.binomial(1, expit(0.2 * l2 + 0.3 * a1 - 0.1)).astype(float)
    c2 = rng.binomial(1, expit(2.5 - 0.2 * l2)).astype(float)
    l3 = 0.4 * l2 + 0.3 * w1 - 0.5 * a2 + rng.normal(size=n)
    a3 = rng.binomial(1, expit(0.2 * l3 + 0.3 * a2 - 0.1)).astype(float)
    c3 = rng.binomial(1, expit(2.5 - 0.2 * l3)).astype(float)
    eta = (
        -0.2
        + 0.4 * w1
        + 0.3 * l2
        + 0.3 * l3
        + a3 * (1.5 * l3 - 0.6 * a2 + 0.5 * a1)
        + a2 * (1.2 * l2 - 0.5 * a1 + 0.6)
        + a1 * (1.2 * w1 + 0.6)
    )
    columns = {"W1": w1, "W2": w2, "A1": a1, "C1": c1, "L2": l2, "A2": a2, "C2": c2}
    columns.update({"L3": l3, "A3": a3, "C3": c3})
    last = c1 * c2 * c3
    if four:
        l4 = 0.4 * l3 - 0.4 * a3 + rng.normal(size=n)
        a4 = rng.binomial(1, expit(0.2 * l4 + 0.2 * a3)).astype(float)
        c4 = rng.binomial(1, expit(2.5 - 0.1 * l4)).astype(float)
        eta = eta + 0.3 * l4 + a4 * (1.2 * l4 - 0.4 * a3 + 0.2)
        columns.update({"L4": l4, "A4": a4, "C4": c4})
        last = last * c4
    columns["Y"] = rng.binomial(1, expit(eta)).astype(float)
    frame = pd.DataFrame(columns)
    names = list(frame.columns)
    for node, censor in enumerate(["C1", "C2", "C3", "C4"][: 4 if four else 3], start=1):
        later = names[names.index(censor) + 1 :]
        frame.loc[frame[censor] == 0, later] = np.nan
        if node > 1:
            frame.loc[frame[f"C{node - 1}"].isna(), [censor]] = np.nan
    frame.loc[last == 0, "Y"] = np.nan
    return frame


def fit(frame: pd.DataFrame | None = None, regimens: Any = None, **overrides: Any) -> Any:
    frame = panel() if frame is None else frame
    regimens = LearnedRegimen() if regimens is None else regimens
    return LTMLE(regimens, **settings(**overrides)).fit(frame, **COLUMNS)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return panel()


@pytest.fixture(scope="module")
def result(frame: pd.DataFrame) -> LongitudinalResult:
    return fit(frame)


def _training(folds: Any, fold: int, n: int) -> np.ndarray:
    rows = np.zeros(n, dtype=bool)
    rows[next(train for k, (train, _) in enumerate(folds) if k == fold)] = True
    return rows


def _longhand(frame: pd.DataFrame, train: np.ndarray, *, four: bool = False, **kw: Any) -> Longhand:
    spec = FOUR if four else COLUMNS
    history = [*HISTORY, [*HISTORY[-1], "L4"]] if four else HISTORY
    return q_learning(
        frame,
        train,
        treatment=spec["treatment"],
        censoring=spec["censoring"],
        history=history,
        outcome="Y",
        outcome_model=logistic,
        pseudo_model=LinearRegression,
        **kw,
    )


def _relearned(result: LongitudinalResult) -> LearnedRules:
    """The result's rules, learned again with the fit's learners, every prefix's blip kept."""
    return learned.learn_fold_rules(
        result.data,
        learned_plan(LearnedRegimen(), result.data),
        folds=result.folds,
        scaler=result.scaler,
        outcome_learner=logistic(),
        pseudo_learner=LinearRegression(),
        keep_branch_blips=True,
    )


def _common(result: LongitudinalResult, fold: int) -> dict[str, Any]:
    return {
        "scaler": result.scaler,
        "outcome_learner": logistic(),
        "pseudo_learner": LinearRegression(),
        "train": _training(result.folds, fold, result.data.n),
        "fold": fold,
        "bounds": None,
    }


# --------------------------------------------------------------------------- W-K-L4


def _check_longhand(frame: pd.DataFrame, result: LongitudinalResult, *, four: bool) -> None:
    record = result.learned_regimen
    assert record is not None
    rules = _relearned(result)
    horizon = 4 if four else 3
    assert record.fold_rules.shape == (FOLDS, len(frame), horizon)
    for fold in range(FOLDS):
        hand = _longhand(frame, _training(result.folds, fold, len(frame)), four=four)
        # Every prefix's blip at every node below node 1, column by column.
        for node, (mine, theirs) in enumerate(
            zip(rules.branch_blips[fold], hand.branch_blips, strict=True), start=2
        ):
            assert mine.shape == (len(frame), 2 ** (node - 1))
            for column in range(mine.shape[1]):
                np.testing.assert_allclose(
                    mine[:, column], theirs[:, column], atol=1e-7, equal_nan=True
                )
        np.testing.assert_allclose(record.fold_blips[fold], hand.blips, atol=1e-7, equal_nan=True)
        assert np.array_equal(record.fold_rules[fold], hand.rules)


def test_wk_l4_each_fold_is_a_longhand_q_learning_refit_at_three_nodes(
    frame: pd.DataFrame, result: LongitudinalResult
) -> None:
    _check_longhand(frame, result, four=False)
    record = result.learned_regimen
    assert record is not None
    # Nonzero premises: every node treats inside (0.15, 0.85) in every fold.
    for node in record.nodes:
        assert all(0.15 < share < 0.85 for share in node.treated_shares), node
    rules = _relearned(result)
    for fold in range(FOLDS):
        # A censored row's blips are nan, and nan != nan, so the shares read the rows at risk.
        third = rules.branch_blips[fold][1]
        risk3 = ~np.isnan(third[:, 0])
        # Columns: (a1, a2) = (0, 0), (0, 1), (1, 0), (1, 1).
        flips_a1 = np.mean(np.sign(third[risk3, 0]) != np.sign(third[risk3, 2]))
        flips_a2 = np.mean(np.sign(third[risk3, 0]) != np.sign(third[risk3, 1]))
        second = rules.branch_blips[fold][0]
        risk2 = ~np.isnan(second[:, 0])
        flips_second = np.mean(np.sign(second[risk2, 0]) != np.sign(second[risk2, 1]))
        assert min(flips_a1, flips_a2, flips_second) > 0.1, (fold, flips_a1, flips_a2)


def test_wk_l4_four_nodes_fit_and_match_the_longhand() -> None:
    frame = panel(n=1200, four=True)
    result = LTMLE(LearnedRegimen(), **settings()).fit(frame, **FOUR)
    _check_longhand(frame, result, four=True)
    record = result.learned_regimen
    assert record is not None
    assert [node.node for node in record.nodes] == [1, 2, 3, 4]
    assert np.isfinite(result[LABEL].psi) and result[LABEL].std_error > 0
    assert result[LABEL].support.label == "experimental"


# --------------------------------------------------------------------------- W-K2

# The two-node recursion before X11 (b2)(1), kept verbatim so the K-node one is held to it.
# Names it reads: Folds, seed_carried, _single_arm_predictions, _fit_node_regression, _FILLER,
# phase and learned._rule.
_rule = learned._rule


def _two_node_baseline(
    data: Any,
    plan: Any,
    *,
    scaler: Any,
    outcome_learner: Any,
    pseudo_learner: Any,
    train: np.ndarray,
    fold: int | None,
    bounds: dict[int, Any] | None,
    second_rule: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``learned._learn_in_fold`` as it stood at two nodes (main 0950da67), verbatim.

    One fold's backward plug-in Q-learning on its training rows.

    ``second_rule`` replaces the learned second-node rule in the first node's target, for the
    witness that the first-node rule reads the learned one.  ``None`` is the estimator.

    Returns
    -------
    tuple of np.ndarray
        The ``(n, 2)`` assignment, the ``(n, 2)`` blips at it, and the ``(n, 2)`` second-node
        blips under each first-node arm.
    """
    inner = Folds.single(data.n)
    bounds = {} if bounds is None else bounds
    seed = seed_carried(data, scaler, horizon=2)
    first_arm = np.asarray(data.node_codes(1), dtype=float)
    # The second node's regressions run under the observed first-node arm, so every row
    # uncensored after the first node is at risk there and is predicted.  The fit rows of arm
    # ``a1`` are restricted to the training rows that took ``a1``: the regression is the
    # stratified one of the static plan ``(a1, a2)``, and the prediction reaches every row.
    observed = np.zeros_like(plan.values, dtype=float)
    observed[:, 0] = first_arm
    observed_plan = plan.with_assignment(observed)
    at_risk = observed_plan.masks(data).at_risk(2)
    rows = np.arange(data.n)
    second = np.full((data.n, 2), np.nan)
    first = np.full((data.n, 2), np.nan)
    second_rules = np.zeros((data.n, 2))
    for arm in (0, 1):
        took = np.asarray(first_arm == arm)
        with phase("outcome_learner_fit"):
            arms = _single_arm_predictions(
                data,
                observed_plan,
                seed,
                2,
                2,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                folds=inner,
                cause=None,
                fit_rows=train & took,
                outer_fold=fold,
                n_jobs=1,
                # The Q-learning clips to [0, 1], the scale every recursion runs on: a binary
                # outcome, or a continuous one rescaled by q_bounds, so it agrees with the
                # estimator's own clip there.
                clip=(0.0, 1.0),
                bound=bounds.get(2),
            )
        blip = np.where(at_risk, arms[:, 1] - arms[:, 0], np.nan)
        rule = _rule(blip) if second_rule is None else np.asarray(second_rule, dtype=float)
        second[:, arm] = blip
        second_rules[:, arm] = rule
        carried = np.where(at_risk, arms[rows, rule.astype(np.int64)], _FILLER)
        values = np.zeros_like(plan.values, dtype=float)
        values[:, 0] = float(arm)
        values[:, 1] = rule
        branch = plan.with_assignment(values)
        node = _fit_node_regression(
            data,
            branch,
            carried,
            1,
            2,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=inner,
            cause=None,
            masks=branch.masks(data),
            fit_rows=train,
            outer_fold=fold,
            bound=bounds.get(1),
        )
        first[:, arm] = node.initial
    first_blip = first[:, 1] - first[:, 0]
    first_rule = _rule(first_blip)
    chosen = first_rule.astype(np.int64)
    assignment = np.column_stack([first_rule, second_rules[rows, chosen]])
    blips = np.column_stack([first_blip, second[rows, chosen]])
    return assignment, blips, second


@pytest.mark.parametrize("bounded", [False, True])
def test_wk2_two_nodes_learn_the_rules_they_learned_before(bounded: bool) -> None:
    """At two nodes the K-node recursion returns the shipped one's arrays exactly."""
    frame = two_node.panel()
    result = two_node.fit(frame)
    data = result.data
    plan = learned_plan(LearnedRegimen(), data)
    bounds = None
    if bounded:
        declared = {1: (0.45, 0.55), 2: (0.35, 0.65)}
        estimator_ = LTMLE(LearnedRegimen(), **two_node.settings(node_bounds=declared))
        resolved, _ = estimator_._resolve_node_bounds(data, result.scaler)
        assert resolved is not None
        bounds = resolved[None]
    for fold in range(two_node.FOLDS):
        common = {
            "scaler": result.scaler,
            "outcome_learner": two_node.logistic(),
            "pseudo_learner": LinearRegression(),
            "train": _training(result.folds, fold, data.n),
            "fold": fold,
            "bounds": bounds,
        }
        assignment, blips, (second,) = learned._learn_in_fold(
            data, plan, keep_branch_blips=True, **common
        )
        old_assignment, old_blips, old_second = _two_node_baseline(data, plan, **common)
        assert np.array_equal(assignment, old_assignment)
        assert np.array_equal(blips, old_blips, equal_nan=True)
        assert np.array_equal(second, old_second, equal_nan=True)
        # The witness hook: later_rules at node 2 is the old second_rule.
        ones = np.ones(data.n)
        injected, _, _ = learned._learn_in_fold(data, plan, later_rules={2: ones}, **common)
        assert np.array_equal(
            injected, _two_node_baseline(data, plan, second_rule=ones, **common)[0]
        )


# --------------------------------------------------------------------------- W-K1


def _known(column: str, cut: float) -> Any:
    return lambda history: (history[column] > cut).astype(float)


KNOWN = (_known("W1", 0.2), _known("L2", -0.1), _known("L3", 0.0))


def test_wk1_stubbed_rules_give_the_known_rule_fit_bit_for_bit(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    known = fit(frame, DynamicRegimen("learned regimen", KNOWN, rule_kind="known"))
    (known_fit,) = known.fits.values()

    def stub(data: Any, plan: Any, *, folds: Any, **_: Any) -> LearnedRules:
        copies = tuple(np.array(known_fit.assignment, copy=True) for _ in range(folds.n_folds))
        zeros = tuple(np.zeros((data.n, 3)) for _ in range(folds.n_folds))
        return LearnedRules(copies, zeros, (), folds)

    monkeypatch.setattr(estimator, "learn_fold_rules", stub)
    stubbed = fit(frame)
    (stubbed_fit,) = stubbed.fits.values()
    assert stubbed_fit.psi_scaled == known_fit.psi_scaled
    assert np.array_equal(stubbed_fit.influence_curve_scaled, known_fit.influence_curve_scaled)
    assert np.array_equal(stubbed_fit.assignment, known_fit.assignment)
    assert np.array_equal(stubbed_fit.cumulative, known_fit.cumulative)
    assert len(stubbed_fit.steps) == 3
    for step, twin in zip(stubbed_fit.steps, known_fit.steps, strict=True):
        for name in ("at_risk", "trained_on", "initial", "targeted", "clever"):
            assert np.array_equal(getattr(step, name), getattr(twin, name)), name
        assert step.fluctuation.epsilon == twin.fluctuation.epsilon
    assert stubbed[LABEL].psi == known[LABEL].psi
    assert stubbed[LABEL].curve_std_error == known[LABEL].std_error
    assert stubbed[LABEL].folds is not None
    assert stubbed[LABEL].std_error ** 2 == pytest.approx(
        known[LABEL].std_error ** 2 + max(0, stubbed[LABEL].folds.covariance), rel=1e-10
    )
    for column in range(3):
        share = float(np.mean(known_fit.assignment[:, column]))
        assert 0.2 < share < 0.8, (column, share)


def test_wk1b_each_fold_is_evaluated_under_its_own_rules(result: LongitudinalResult) -> None:
    data = result.data
    record = result.learned_regimen
    assert record is not None
    (fit_,) = result.fits.values()
    plan = learned_plan(LearnedRegimen(), data)
    owner = np.asarray(result.folds.assignment)
    for fold in range(FOLDS):
        own = plan.with_assignment(record.fold_rules[fold].astype(float))
        nodes = untargeted_recursion(
            data,
            own,
            masks=own.masks(data),
            horizon=3,
            scaler=result.scaler,
            cause=None,
            outcome_learner=logistic(),
            pseudo_learner=LinearRegression(),
            fit_rows=_training(result.folds, fold, data.n),
            outer_fold=fold,
        )
        held = owner == fold
        for node in nodes:
            step = fit_.steps[node.time - 1]
            assert np.array_equal(step.initial[held], node.initial[held]), (fold, node.time)
    assert np.mean(record.fold_rules[0] != record.fold_rules[1]) > 0.05


# --------------------------------------------------------------------------- W-K1c

_CUTS = (0.0, 0.2, 0.4)


def _newton_intercept(
    target: np.ndarray, offset: np.ndarray, weights: np.ndarray, rows: np.ndarray
) -> float:
    epsilon = 0.0
    for _ in range(200):
        raw = expit(offset[rows] + epsilon)
        step = float(np.sum(weights[rows] * (target[rows] - raw))) / float(
            np.sum(weights[rows] * raw * (1.0 - raw))
        )
        epsilon += step
        if abs(step) < 1e-15:
            break
    return epsilon


def _longhand_targeting(
    data: Any,
    folds: Any,
    initial: dict[int, np.ndarray],
    clever: dict[int, np.ndarray],
    following: dict[int, np.ndarray],
    at_risk: dict[int, np.ndarray],
    *,
    clip: dict[int, tuple[float, float]],
    per_fold: bool = False,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Node 3, then 2, then 1: one logistic intercept per node over every follower.

    The shipped solve clips the start alone, into ``clip``, the interval of its node.
    """
    horizon = data.n_times
    owner = np.asarray(folds.assignment)
    observed = np.asarray(data.uncensored, dtype=bool).all(axis=1)
    outcome = np.where(observed, np.nan_to_num(np.asarray(data.outcome, dtype=float)), 0.0)
    carried = outcome
    targeted: dict[int, np.ndarray] = {}
    for time in range(horizon, 0, -1):
        offset = logit(np.clip(initial[time], *clip[time]))
        value = np.full(data.n, np.nan)
        groups = [owner == k for k in range(folds.n_folds)] if per_fold else [np.ones(data.n, bool)]
        for group in groups:
            epsilon = _newton_intercept(carried, offset, clever[time], following[time] & group)
            value[group] = expit(offset[group] + epsilon)
        targeted[time] = np.where(at_risk[time], value, np.nan)
        carried = np.where(at_risk[time], value, 0.0)
    z = targeted[1].copy()
    for time in range(1, horizon + 1):
        nxt = targeted[time + 1] if time < horizon else outcome
        z = z + np.where(following[time], clever[time] * (nxt - targeted[time]), 0.0)
    return targeted, z


def test_wk1c_fold_specific_rules_target_through_one_pooled_fluctuation(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = frame["W1"].to_numpy()
    second = np.nan_to_num(frame["L2"].to_numpy(), nan=-np.inf) > -0.1
    third = np.nan_to_num(frame["L3"].to_numpy(), nan=-np.inf) > 0.0
    triples = tuple(
        np.column_stack([(first > c).astype(float), second.astype(float), third.astype(float)])
        for c in _CUTS
    )

    def stub(data: Any, plan: Any, *, folds: Any, **_: Any) -> LearnedRules:
        zeros = tuple(np.zeros((data.n, 3)) for _ in range(folds.n_folds))
        return LearnedRules(tuple(t.copy() for t in triples), zeros, (), folds)

    monkeypatch.setattr(estimator, "learn_fold_rules", stub)
    result = fit(frame)
    (fit_,) = result.fits.values()
    data, folds = result.data, result.folds
    owner = np.asarray(folds.assignment)
    stitched = np.zeros((data.n, 3))
    for k, triple in enumerate(triples):
        stitched[owner == k] = triple[owner == k]
    np.testing.assert_array_equal(fit_.assignment, stitched)
    assert float(np.mean(triples[0][:, 0] != triples[2][:, 0])) > 0.1

    plan = learned_plan(LearnedRegimen(), data)
    initial = {time: np.full(data.n, np.nan) for time in (1, 2, 3)}
    for k, triple in enumerate(triples):
        own = plan.with_assignment(triple)
        nodes = untargeted_recursion(
            data,
            own,
            masks=own.masks(data),
            horizon=3,
            scaler=result.scaler,
            cause=None,
            outcome_learner=logistic(),
            pseudo_learner=LinearRegression(),
            fit_rows=_training(folds, k, data.n),
            outer_fold=k,
        )
        for node in nodes:
            initial[node.time][owner == k] = node.initial[owner == k]
    stitched_plan = plan.with_assignment(stitched)
    masks = stitched_plan.masks(data)
    mechanism = fit_mechanism(
        data,
        (stitched_plan,),
        treatment_learner=logistic(),
        censoring_learner=logistic(),
        folds=folds,
    )
    cumulative = mechanism.cumulative(data, stitched_plan, result.config.g_bounds)
    times = (1, 2, 3)
    following = {t: np.asarray(masks.following(t), dtype=bool) for t in times}
    at_risk = {t: np.asarray(masks.at_risk(t), dtype=bool) for t in times}
    clever = {t: np.where(following[t], 1.0 / cumulative[:, t - 1], 0.0) for t in times}
    for time in times:
        rows = at_risk[time]
        np.testing.assert_array_equal(initial[time][rows], fit_.steps[time - 1].initial[rows])
    clip = {}
    for step in fit_.steps:
        floor = step.fluctuation.outcome_floor
        clip[step.time] = (floor.lower, floor.upper)
    targeted, z = _longhand_targeting(data, folds, initial, clever, following, at_risk, clip=clip)
    for step in fit_.steps:
        rows = at_risk[step.time]
        np.testing.assert_allclose(step.targeted[rows], targeted[step.time][rows], atol=1e-8)
    psi = float(np.mean(targeted[1]))
    assert fit_.psi_scaled == pytest.approx(psi, abs=1e-8)
    np.testing.assert_allclose(fit_.influence_curve_scaled, z - psi, atol=1e-8)
    per_fold, _ = _longhand_targeting(
        data, folds, initial, clever, following, at_risk, clip=clip, per_fold=True
    )
    assert float(np.nanmax(np.abs(per_fold[1] - targeted[1]))) > 1e-4


# --------------------------------------------------------------------------- W-K3


def test_wk3_each_nodes_pooled_score_is_solved_at_each_rows_rule(
    result: LongitudinalResult,
) -> None:
    (fit_,) = result.fits.values()
    data = result.data
    scores = [
        float(
            np.sum(np.where(s.trained_on, s.clever * (s.pseudo_outcome - s.targeted), 0)) / data.n
        )
        for s in fit_.steps
    ]
    assert len(scores) == 3 and all(abs(score) < 1e-8 for score in scores), scores
    record = result.learned_regimen
    assert record is not None
    other = learned_plan(LearnedRegimen(), data).with_assignment(record.fold_rules[0].astype(float))
    mechanism = fit_mechanism(
        data,
        (other,),
        treatment_learner=logistic(),
        censoring_learner=logistic(),
        folds=result.folds,
    )
    _, cumulative = mechanism.cumulative_with_unbounded(data, other, result.config.g_bounds)
    masks = other.masks(data)
    mutated = [
        float(
            np.sum(
                np.where(masks.following(t), 1.0 / cumulative[:, t - 1], 0.0)
                * (s.pseudo_outcome - s.targeted)
            )
        )
        / data.n
        for t, s in enumerate(fit_.steps, start=1)
    ]
    assert max(abs(score) for score in mutated) > 1e-3, mutated


# --------------------------------------------------------------------------- W-K4


def test_wk4_each_earlier_rule_reads_the_learned_later_rules(
    frame: pd.DataFrame, result: LongitudinalResult
) -> None:
    data = result.data
    plan = learned_plan(LearnedRegimen(), data)
    ones = np.ones(data.n)
    for fold in range(FOLDS):
        common = _common(result, fold)
        own, _, _ = learned._learn_in_fold(data, plan, **common)
        above_two, _, _ = learned._learn_in_fold(data, plan, later_rules={3: ones}, **common)
        above_one, _, _ = learned._learn_in_fold(
            data, plan, later_rules={2: ones, 3: ones}, **common
        )
        moved_two = float(np.mean(own[:, 1] != above_two[:, 1]))
        moved_one = float(np.mean(own[:, 0] != above_one[:, 0]))
        assert moved_two > 0.10 and moved_one > 0.10, (fold, moved_two, moved_one)
        # The longhand agrees on what the injected later rules do.
        hand = _longhand(frame, common["train"], later_rules={3: ones})
        assert np.array_equal(hand.rules, above_two)


def test_wk4_node_three_reads_both_bits_of_its_prefix(
    frame: pd.DataFrame, result: LongitudinalResult
) -> None:
    """Reading node 3 at a prefix that flips only a1, or only a2, changes its code."""
    record = result.learned_regimen
    assert record is not None
    uncensored = np.asarray(result.data.uncensored_through(2))
    for fold in range(FOLDS):
        hand = _longhand(frame, _training(result.folds, fold, len(frame)))
        rules = record.fold_rules[fold].astype(np.int64)
        node3 = hand.branch_rules[2]
        rows = np.arange(len(frame))
        own = node3[rows, 2 * rules[:, 0] + rules[:, 1]]
        assert np.array_equal(own, rules[:, 2])
        for flipped in (2 * (1 - rules[:, 0]) + rules[:, 1], 2 * rules[:, 0] + 1 - rules[:, 1]):
            moved = float(np.mean(node3[rows, flipped][uncensored] != own[uncensored]))
            assert moved > 0.05, (fold, moved)


# --------------------------------------------------------------------------- W-K5, W-K6


def test_wk5_the_variance_is_the_stacked_curve_centred_at_the_pooled_estimate(
    result: LongitudinalResult,
) -> None:
    (fit_,) = result.fits.values()
    n = result.data.n
    z = fit_.steps[0].targeted.copy()
    for step in fit_.steps:
        z = z + np.where(step.trained_on, step.clever * (step.pseudo_outcome - step.targeted), 0)
    psi = float(np.mean(fit_.steps[0].targeted))
    np.testing.assert_allclose(z - psi, fit_.influence_curve_scaled, atol=1e-12)
    variance = float(np.sum((z - psi) ** 2)) / n**2
    estimate = result[LABEL]
    assert estimate.curve_std_error**2 == pytest.approx(variance * n / (n - 1), rel=1e-10)
    assert estimate.folds is not None
    assert estimate.std_error**2 == pytest.approx(
        variance * n / (n - 1) + max(0, estimate.folds.covariance), rel=1e-10
    )
    owner = np.asarray(result.folds.assignment)
    centred = sum(float(np.sum((z[owner == k] - z[owner == k].mean()) ** 2)) for k in range(FOLDS))
    assert abs(centred / n**2 - variance) / variance > 1e-4


def test_wk6_a_validation_outcome_moves_no_rule_of_its_fold(
    frame: pd.DataFrame, result: LongitudinalResult
) -> None:
    held = np.asarray(result.folds.assignment) == 0
    perturbed = frame.copy()
    rows = held & perturbed["Y"].notna().to_numpy()
    perturbed.loc[rows, "Y"] = 1.0 - perturbed.loc[rows, "Y"]
    again = _longhand(perturbed, _training(result.folds, 0, len(frame)))
    record = result.learned_regimen
    assert record is not None
    assert np.array_equal(again.rules, record.fold_rules[0])
    # Premise: a fold whose training rows hold the perturbed outcomes moves.
    other = _longhand(perturbed, _training(result.folds, 1, len(frame)))
    assert float(np.mean(other.rules != record.fold_rules[1])) > 0.02


# --------------------------------------------------------------------------- W-K7


def test_wk7_the_record_reads_each_node_on_its_rows(result: LongitudinalResult) -> None:
    data = result.data
    record = result.learned_regimen
    assert record is not None
    assert record.fold_rules.shape == record.fold_blips.shape == (FOLDS, data.n, 3)
    owner = np.asarray(result.folds.assignment)
    codes = np.column_stack([np.asarray(data.node_codes(t), dtype=float) for t in (1, 2, 3)])
    for fold in range(FOLDS):
        rules = record.fold_rules[fold]
        at_risk = owner == fold
        for column, node in enumerate(record.nodes):
            if column:
                at_risk = at_risk & (codes[:, column - 1] == rules[:, column - 1])
            rows = at_risk & np.asarray(data.uncensored_through(column))
            assert node.treated_shares[fold] == pytest.approx(float(np.mean(rules[rows, column])))
            gaps = np.quantile(
                np.abs(record.fold_blips[fold, rows, column]), record.quantile_levels
            )
            np.testing.assert_allclose(node.gap_quantiles[fold], gaps)
    third = record.fold_rules[:, :, 2]
    rows = np.asarray(data.uncensored_through(2))
    disagree = float(np.mean(np.any(third[:, rows] != third[:1, rows], axis=0)))
    assert record.nodes[2].rule_disagreement == pytest.approx(disagree)
    text = record.describe()
    assert "rule sequences" in text and "from node 3 back to node 1" in text
    assert "Node 3 (A3)" in text


def test_wk7_save_load_and_dumps_loads_keep_the_record(
    result: LongitudinalResult, tmp_path: Path
) -> None:
    path = tmp_path / "learned.cleverly"
    result.save(path)
    for again in (cleverly.load(path), loads(dumps(result))):
        record, twin = result.learned_regimen, again.learned_regimen
        assert record is not None and twin is not None
        assert np.array_equal(record.fold_rules, twin.fold_rules)
        assert again[LABEL].psi == result[LABEL].psi


# --------------------------------------------------------------------------- W-K8, W-K9


def test_wk8_a_tie_assigns_the_lower_arm_at_every_node(result: LongitudinalResult) -> None:
    data = result.data
    constant = DummyRegressor(strategy="constant", constant=0.5)
    common = {**_common(result, 0), "outcome_learner": constant, "pseudo_learner": constant}
    assignment, blips, branch = learned._learn_in_fold(
        data, learned_plan(LearnedRegimen(), data), keep_branch_blips=True, **common
    )
    assert np.nanmax(np.abs(blips)) == 0.0
    assert all(np.nanmax(np.abs(b)) == 0.0 for b in branch) and len(branch) == 2
    np.testing.assert_array_equal(assignment, np.zeros((data.n, 3)))


def test_wk9_an_empty_last_node_stratum_refuses_before_any_learner(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")

    monkeypatch.setattr(estimator, "learn_fold_rules", boom)
    sparse = frame.copy()
    # No row took (1, 1, 1): every such row's third arm becomes 0.
    hit = (sparse["A1"] == 1) & (sparse["A2"] == 1) & (sparse["A3"] == 1)
    sparse.loc[hit, "A3"] = 0.0
    with pytest.raises(LongitudinalError) as caught:
        fit(sparse)
    assert "learned regimen branch (1, 1, 1)" in str(caught.value)


# --------------------------------------------------------------------------- W-K10


def _refused(call: Any, *needles: str) -> None:
    with pytest.raises(CapabilityError) as caught:
        call()
    refusal = caught.value.refusal
    assert refusal is not None and refusal.reason is RefusalReason.IMPLEMENTATION_GAP
    for needle in needles:
        assert needle in str(caught.value), needle


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"repeats": 2}, "Set repeats=1"),
        ({"n_folds": 1}, "Set n_folds to 2 or more"),
        ({"n_bootstrap": 9}, "Set n_bootstrap=0"),
    ],
)
def test_wk10_setting_refusals_hold_at_three_nodes(
    frame: pd.DataFrame, overrides: dict[str, Any], needle: str
) -> None:
    _refused(lambda: fit(frame, **overrides), needle)


def test_wk10_a_selector_below_the_last_node_refuses_at_three_nodes(frame: pd.DataFrame) -> None:
    from sklearn.linear_model import LassoCV

    _refused(
        lambda: fit(frame, pseudo_learner=LassoCV()),
        "the regression below the last node of a LearnedRegimen (pseudo_learner) is LassoCV,",
        "cross-validated risk",
    )


def test_wk10_one_step_weights_and_clusters_refuse_at_three_nodes(frame: pd.DataFrame) -> None:
    _refused(
        lambda: fit(frame, survival_model="hazard", targeting="one_step", pseudo_learner=None),
        "one-step",
    )
    weighted = frame.assign(w=1.0 + (frame["W2"] > 0))
    _refused(
        lambda: LTMLE(LearnedRegimen(), **settings()).fit(weighted, weights="w", **COLUMNS),
        "Omit weights=",
    )
    clustered = frame.assign(cluster=np.arange(len(frame)) // 2)
    _refused(
        lambda: LTMLE(LearnedRegimen(), **settings()).fit(clustered, id="cluster", **COLUMNS),
        "Omit id=",
    )


def test_wk10_msm_refuses_at_three_nodes(frame: pd.DataFrame) -> None:
    from cleverly.msm import MSM

    def design(label: Any, horizon: int, baseline: Any) -> np.ndarray:
        return np.ones((len(baseline), 1))

    msm = MSM(design=design, terms=("(intercept)",), design_kind="known")
    _refused(lambda: fit(frame, msm=msm), "Omit msm=")


def test_wk10_one_node_refuses_with_the_point_treatment_alternative(frame: pd.DataFrame) -> None:
    one = {
        "outcome": "Y",
        "treatment": ["A1"],
        "baseline": ["W1", "W2"],
        "time_varying": [[]],
        "censoring": ["C1"],
    }
    observed = frame.assign(Y=np.where(frame["C1"] == 1, frame["Y"].fillna(0.0), np.nan))
    _refused(
        lambda: LTMLE(LearnedRegimen(), **settings()).fit(observed, **one),
        "two or more decision nodes, and this design has 1",
        "TMLE(learned_rule=LearnedRule())",
    )


def test_declared_node_bounds_reach_every_q_learning_regression_at_three_nodes(
    result: LongitudinalResult,
) -> None:
    """A binding bound at each node narrows that node's blips to its width, under every prefix."""
    data = result.data
    # Widest at the last node: a later node that read an earlier node's bound would keep its
    # blips inside that narrower width, which the check below refuses.
    declared = {1: (0.45, 0.55), 2: (0.4, 0.6), 3: (0.35, 0.65)}
    estimator_ = LTMLE(LearnedRegimen(), **settings(node_bounds=declared))
    resolved, _ = estimator_._resolve_node_bounds(data, result.scaler)
    assert resolved is not None
    plan = learned_plan(LearnedRegimen(), data)
    common = _common(result, 0)
    common.pop("bounds")
    _, free_blips, free_branch = learned._learn_in_fold(
        data, plan, bounds=None, keep_branch_blips=True, **common
    )
    _, blips, branch = learned._learn_in_fold(
        data, plan, bounds=resolved[None], keep_branch_blips=True, **common
    )
    widths = {1: 0.1, 2: 0.2, 3: 0.3}
    pairs = [(1, blips[:, 0], free_blips[:, 0])] + [
        (node, branch[node - 2], free_branch[node - 2]) for node in (2, 3)
    ]
    for node, bounded, free in pairs:
        assert np.nanmax(np.abs(bounded)) <= widths[node] + 1e-12, node
        # Premise: the bound binds at this node.
        assert np.nanmax(np.abs(free)) > widths[node] + 0.05, node
        if node > 1:
            # Measured 0.18 at node 2 and 0.30 at node 3: wider than the earlier node's bound.
            assert np.nanmax(np.abs(bounded)) > widths[node - 1] + 0.02, node


def test_the_estimator_path_keeps_no_branch_blips(monkeypatch: pytest.MonkeyPatch) -> None:
    """``LTMLE`` learns its rules without keeping every prefix's blips (they cost memory)."""
    seen: list[Any] = []
    shipped = learned.learn_fold_rules

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(shipped(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(estimator, "learn_fold_rules", spy)
    fit(panel(n=600))
    assert seen and seen[0].branch_blips == ()


# --------------------------------------------------------------------------- W-K11


def _guarded(regimens: Any, frame: pd.DataFrame, columns: dict[str, Any], **kw: Any) -> Any:
    """The counts the guard received and the fit's parent ``tracemalloc`` peak."""
    import tracemalloc

    from cleverly.longitudinal import _memory_guard as guard

    seen: dict[str, Any] = {}
    shipped = guard.fit_counts

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen["counts"] = shipped(*args, **kwargs)
        return seen["counts"]

    estimator = LTMLE(regimens, **settings(**kw))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "fit_counts", spy)
        tracemalloc.start()
        try:
            estimator.fit(frame, **columns)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return seen["counts"], peak


@pytest.mark.parametrize(("nodes", "n"), [(3, 2000), (4, 2000), (3, 20000), (4, 20000)])
def test_wk11_the_guard_counts_every_branch_plan_and_bounds_the_peak(nodes: int, n: int) -> None:
    """The guard counts the 2^K branch plans and no band, and its prediction bounds the peak.

    Measured on this branch: the prediction reads 2.88 to 10.84 times the traced peak. A mutation
    counting one plan still reads up to 1.48, above the 1.35 bound, so the test pins the count.
    """
    from cleverly.longitudinal import _memory_guard as guard

    four = nodes == 4
    counts, peak = _guarded(
        LearnedRegimen(), panel(n, seed=3, four=four), FOUR if four else COLUMNS
    )
    assert (counts.plans, counts.learned_nodes) == (2**nodes, nodes)
    assert not counts.simultaneous
    assert guard.predict(counts).predicted >= 1.35 * peak
    assert f"{2**nodes} regimens" in guard.outside_range(counts)


def _memory_refusal(regimens: Any, frame: pd.DataFrame, columns: dict[str, Any]) -> str:
    from cleverly.longitudinal import _memory_guard as guard

    counts, _ = _guarded(regimens, frame, columns)
    predicted = guard.predict(counts).predicted
    with pytest.raises(guard.LongitudinalMemoryError) as caught:
        LTMLE(regimens, **settings(), max_memory_bytes=predicted - 1).fit(frame, **columns)
    assert caught.value.predicted == predicted
    return str(caught.value)


@pytest.mark.parametrize("nodes", [2, 3, 4])
def test_wk11_a_learned_refusal_states_no_factor_and_no_band(nodes: int) -> None:
    if nodes == 2:
        frame, columns = two_node.panel(), two_node.COLUMNS
    else:
        frame, columns = panel(seed=3, four=nodes == 4), FOUR if nodes == 4 else COLUMNS
    text = _memory_refusal(LearnedRegimen(), frame, columns)
    assert (
        f"For a learned regimen at {nodes} nodes the prediction counts each of its "
        f"{2**nodes} branch plans as a full recursion"
    ) in " ".join(text.split())
    assert "up to 3.5 times" not in text
    assert "simultaneous band" not in text
    assert "fewer regimens" not in text and "fewer horizons" not in text


def test_wk11_a_static_refusal_keeps_the_factor() -> None:
    from itertools import product

    regimens = [Regimen(f"static {arms}", arms) for arms in product((0, 1), repeat=3)]
    text = " ".join(_memory_refusal(regimens, panel(seed=3), COLUMNS).split())
    assert "up to 3.5 times" in text
    assert "learned regimen" not in text


def test_wk11_a_learned_fit_counts_no_band() -> None:
    """``fit_counts`` drops the band for a learned regimen only: forced on, the counts differ."""
    from cleverly.longitudinal import _memory_guard as guard

    counts, _ = _guarded(LearnedRegimen(), panel(seed=3), COLUMNS)
    banded = replace(counts, simultaneous=True)
    assert guard.predict(banded).band > 0 == guard.predict(counts).band


# --------------------------------------------------------------------------- support


def test_three_nodes_read_experimental(result: LongitudinalResult) -> None:
    support = result[LABEL].support
    assert support.label == "experimental"
    assert support.row is None
