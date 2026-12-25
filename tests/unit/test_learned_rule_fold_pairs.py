"""The rules a learned-rule fit learns without each pair of outer folds (X332).

The covariance between folds reads them.  Each matrix is compared with direct fits on the rows
outside the pair, for every way the package learns a rule.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.bases import Modifiers
from cleverly.estimators import _nuisance as nuisance_module
from cleverly.exceptions import DataError
from cleverly.interventions import LearnedRule
from cleverly.interventions import _rule_learners as learners_module
from cleverly.interventions.learned import check_pair_rules, freeze_learned_rule, pair_rules
from tests.unit._learned_rule_support import (
    COVARIATES,
    fit,
    law_frame,
    learned_tmle,
    outcome_learner,
)


def pairs_of(result: Any) -> np.ndarray:
    """The pair matrix of the first split."""
    rules = pair_rules(result.repeats[0].nuisance)
    assert rules is not None
    return rules


def by_hand(result: Any) -> np.ndarray:
    """The plug-in rule of a pooled regression refitted outside each ordered pair."""
    data = result.data
    folds = result.repeats[0].nuisance.folds
    n_folds, assignment = folds.n_folds, np.asarray(folds.assignment)
    design = np.asarray(data.treatment_design())
    outcome = np.asarray(data.outcome)
    out = np.zeros((data.n, n_folds), dtype=np.int8)
    for u in range(n_folds):
        for v in range(n_folds):
            train = (assignment != u) & (assignment != v)
            model = outcome_learner().fit(design[train], outcome[train])
            rows = np.flatnonzero(assignment == v)
            values = [
                model.predict_proba(np.asarray(data.counterfactual_design(arm))[rows])[:, 1]
                for arm in data.arm_codes
            ]
            out[rows, u] = np.argmax(values, axis=0)
    return out


def test_the_plug_in_pairs_equal_direct_fits_outside_both_folds() -> None:
    frame = law_frame(300, 3)
    result = fit(frame, n_folds=4)
    actual = pairs_of(result)
    np.testing.assert_array_equal(actual, by_hand(result))
    # The pairs differ from the fold rules, so the comparison sees which rows a pair leaves out.
    fold_rules = result.repeats[0].nuisance.regimes.fold_rules
    assert np.any(actual != fold_rules)


def test_one_regression_per_arm_learns_the_pairs_per_arm() -> None:
    frame = law_frame(300, 3)
    result = fit(frame, n_folds=3, outcome_by_arm=True, outcome_learner=LogisticRegression())
    assignment = np.asarray(result.repeats[0].nuisance.folds.assignment)
    covariates = frame[list(COVARIATES)].to_numpy(float)
    actual = pairs_of(result)
    for u, v in ((0, 1), (2, 1), (0, 2)):
        train = (assignment != u) & (assignment != v)
        rows = np.flatnonzero(assignment == v)
        values = []
        for arm in (0.0, 1.0):
            own = train & (frame["A"].to_numpy() == arm)
            model = LogisticRegression().fit(covariates[own], frame["Y"].to_numpy()[own])
            values.append(model.predict_proba(covariates[rows])[:, 1])
        np.testing.assert_array_equal(actual[rows, u], np.argmax(values, axis=0))


def test_three_arms_store_the_arm_codes_of_the_pairs() -> None:
    frame = law_frame(400, 5)
    rng = np.random.default_rng(5)
    frame["A"] = rng.integers(0, 3, len(frame)).astype(float)
    result = fit(frame, n_folds=3)
    actual = pairs_of(result)
    np.testing.assert_array_equal(actual, by_hand(result))
    assert set(np.unique(actual)) == {0, 1, 2}


def test_each_level_of_an_intermediate_has_the_pairs_of_its_own_rule() -> None:
    frame = law_frame(400, 6)
    rng = np.random.default_rng(6)
    frame["Z"] = rng.integers(0, 2, len(frame)).astype(float)
    results = learned_tmle(n_folds=3).fit(
        frame, outcome="Y", treatment="A", covariates=COVARIATES, intermediate="Z"
    )
    design = frame[["A", "Z", *COVARIATES]].to_numpy(float)
    matrices = []
    for level in (0.0, 1.0):
        result = next(r for r in results.values() if r.intermediate_value == level)
        assignment = np.asarray(result.repeats[0].nuisance.folds.assignment)
        rows = np.flatnonzero(assignment == 1)
        train = assignment == 0
        model = outcome_learner().fit(design[train], frame["Y"].to_numpy()[train])
        values = []
        for arm in (0.0, 1.0):
            moved = design[rows].copy()
            moved[:, 0], moved[:, 1] = arm, level
            values.append(model.predict_proba(moved)[:, 1])
        matrices.append(pairs_of(result))
        np.testing.assert_array_equal(matrices[-1][rows, 2], np.argmax(values, axis=0))
    assert np.any(matrices[0] != matrices[1])


RULES = {
    "blip": lambda: LearnedRule(loss="blip", learner=LinearRegression()),
    "weighted_classification": lambda: LearnedRule(
        loss="weighted_classification", learner=LogisticRegression()
    ),
    "ep": lambda: LearnedRule(loss="ep", modifiers=Modifiers(["W1"], domains={"W1": (-1, 1)})),
}


@pytest.mark.parametrize("loss", sorted(RULES))
def test_a_rule_learner_is_fitted_once_per_pair_on_the_rows_outside_it(
    loss: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = learners_module.fit_fold_rule
    calls: list[tuple[np.ndarray, int, Any]] = []

    def recording(data: Any, train: np.ndarray, **settings: Any) -> Any:
        rule = original(data, train, **settings)
        calls.append((np.asarray(train), settings["seed"], rule))
        return rule

    monkeypatch.setattr(learners_module, "fit_fold_rule", recording)
    result = fit(law_frame(400, 7), learned_rule=RULES[loss](), n_folds=3)
    split = result.repeats[0]
    assignment = np.asarray(split.nuisance.folds.assignment)
    covariates = np.asarray(result.data.covariates, dtype=float)
    actual = pairs_of(result)
    # Three fold rules, then one rule for each of the three pairs.
    assert len(calls) == 6
    for (u, v), (train, seed, rule) in zip(((0, 1), (0, 2), (1, 2)), calls[3:], strict=True):
        np.testing.assert_array_equal(train, np.flatnonzero((assignment != u) & (assignment != v)))
        assert seed == learners_module.pair_seed(split.seed, u, v)
        for own, other in ((u, v), (v, u)):
            rows = np.flatnonzero(assignment == own)
            np.testing.assert_array_equal(actual[rows, other], rule.treat(covariates[rows]))


def test_a_pair_seed_has_one_value_per_pair_and_repeats_no_fold_seed() -> None:
    pairs = {(u, v): learners_module.pair_seed(11, u, v) for u in range(10) for v in range(u)}
    folds = {learners_module.inner_seed(11, fold) for fold in range(10)}
    assert len(set(pairs.values())) == len(pairs) == 45
    assert not folds & set(pairs.values())
    assert learners_module.pair_seed(11, 2, 5) == learners_module.pair_seed(11, 5, 2)
    # In the other order the zero padding repeats a fold's own stream.
    padded = np.random.SeedSequence([11, 5, 0]).generate_state(1, dtype=np.uint32)[0]
    assert int(padded) == learners_module.inner_seed(11, 5)


def test_two_workers_give_the_pairs_of_one() -> None:
    frame = law_frame(300, 8)
    one = pairs_of(fit(frame, n_folds=4))
    np.testing.assert_array_equal(one, pairs_of(fit(frame, n_folds=4, n_jobs=2)))


def test_a_fit_without_pairs_stores_none() -> None:
    frame = law_frame(300, 9)
    skipped = fit(frame, learned_rule=LearnedRule(fold_covariance=False))
    assert pair_rules(skipped.repeats[0].nuisance) is None
    assert pair_rules(fit(frame, n_folds=2).repeats[0].nuisance) is None
    in_sample = fit(frame, cross_fit=False, cv_evaluation=False)
    assert pair_rules(in_sample.repeats[0].nuisance) is None
    with pytest.raises(DataError, match="fold_covariance"):
        LearnedRule(fold_covariance=1)  # type: ignore[arg-type]


def rare_class_frame() -> pd.DataFrame:
    """Treated rows lie in two folds of a four-fold split at seed 0."""
    frame = law_frame(200, 10)
    plain = fit(frame, n_folds=4, learned_rule=LearnedRule(fold_covariance=False))
    assignment = np.asarray(plain.repeats[0].nuisance.folds.assignment)
    rows = np.isin(assignment, (1, 2))
    frame["A"] = np.where(rows, frame["A"], 0.0)
    return frame


def test_a_pair_without_an_arm_is_found_before_any_pair_is_fitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **settings: Any) -> Any:
        raise AssertionError("a pair was fitted")

    monkeypatch.setattr(nuisance_module, "_outcome_without_pairs", refuse)
    with pytest.warns(UserWarning, match=r"without fold 1 and fold 2: .*treatment arm 1"):
        result = fit(rare_class_frame(), n_folds=4)
    assert pair_rules(result.repeats[0].nuisance) is None
    value = result.estimates["ey_learned_rule[learned rule]"]
    assert np.isfinite(value.std_error) and value.support.label == "experimental"
    assert "no_fold_covariance" in result.config.support_key.qualifiers


def test_one_split_without_its_pairs_takes_them_from_the_whole_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = nuisance_module.check_pair_support
    calls: list[int] = []

    def second_fails(data: Any, folds: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            with nuisance_module.pair_errors(0, (1,)):
                raise DataError("planted")
        original(data, folds)

    monkeypatch.setattr(nuisance_module, "check_pair_support", second_fails)
    with pytest.warns(UserWarning, match="planted"):
        result = fit(law_frame(300, 11), n_folds=3, repeats=3)
    assert len(calls) == 3
    assert [pair_rules(split.nuisance) for split in result.repeats] == [None, None, None]


def test_a_curve_that_cannot_be_fitted_for_a_pair_keeps_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An EP curve refuses rows without one of its levels, which a pair alone can take away."""
    original = learners_module.fit_fold_rule

    def rare_level(*args: Any, **settings: Any) -> Any:
        if settings.get("fold") is None:
            raise DataError("the level W2 = 1 has no row")
        return original(*args, **settings)

    monkeypatch.setattr(learners_module, "fit_fold_rule", rare_level)
    modifiers = Modifiers(["W1"], domains={"W1": (-1.0, 1.0)})
    rule = LearnedRule(loss="ep", modifiers=modifiers)
    with pytest.warns(UserWarning, match="has no row"):
        result = fit(law_frame(300, 11), n_folds=3, learned_rule=rule)
    assert pair_rules(result.repeats[0].nuisance) is None
    assert result.estimates["ey_learned_rule[learned rule]"].folds is None


def test_only_a_data_or_capability_error_of_a_pair_is_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **settings: Any) -> Any:
        raise ZeroDivisionError("a defect")

    monkeypatch.setattr(nuisance_module, "_outcome_without_pairs", broken)
    with pytest.raises(ZeroDivisionError, match="a defect"):
        fit(law_frame(300, 11), n_folds=3)


def test_the_stored_pairs_are_checked_against_the_split() -> None:
    result = fit(law_frame(300, 12), n_folds=3)
    split = result.repeats[0].nuisance
    rules = pairs_of(result)
    realized = rules[np.arange(300), np.asarray(split.folds.assignment)]
    with pytest.raises(RuntimeError, match="own fold differs"):
        check_pair_rules(1 - rules, realized, split.folds)
    with pytest.raises(RuntimeError, match="shape"):
        check_pair_rules(rules[:, :2], realized, split.folds)


def test_a_frozen_rule_carries_the_pairs_to_its_own_folds_only() -> None:
    frame = law_frame(300, 13)
    result = fit(frame, n_folds=3)
    frozen = freeze_learned_rule(result)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        same = fit(frame, learned_rule=frozen, n_folds=3)
    np.testing.assert_array_equal(pairs_of(same), pairs_of(result))
    with pytest.warns(UserWarning, match="learned on other folds"):
        other = fit(frame, learned_rule=frozen, n_folds=3, random_state=1)
    assert pair_rules(other.repeats[0].nuisance) is None
    assert freeze_learned_rule(other).pair_rules is None
    assert frozen.rows(np.arange(50)).pair_rules is None
    assert frozen.rows(np.arange(50)).pair_folds == ()
