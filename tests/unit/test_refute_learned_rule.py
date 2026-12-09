"""X82 part F4: refutations of a learned-rule fit that hold the realized rules fixed.

``random_common_cause``, ``subset``, ``bootstrap_stability`` and
``bootstrap_measurement_error`` refit with the fit's own fold rules: one realized rule per
source unit.  A subset or a resample carries each kept unit's rule, a duplicated unit twice.
The measurement-error draw perturbs the covariates after the resample, so each unit keeps
the rule at its true covariates, which is the original target.  Each test below recomputes
the refits by hand or records them, and a mutation control that relearns the rule fails it.
"""

from __future__ import annotations

import copy
import importlib
from functools import cache
from typing import Any

import numpy as np
import pytest

from cleverly import CausalStudy, LearnedRuleValue, PointTreatment
from cleverly.exceptions import DataError
from cleverly.interventions import learned
from cleverly.interventions.learned import FrozenLearnedRule
from cleverly.validation import refute
from cleverly.validation.refute import BootstrapMeasurementError, EmpiricalInclusionRule
from tests.unit import _learned_rule_support as support

# ``cleverly.validation.refute`` names the function, so read the module by its path.
refute_module = importlib.import_module("cleverly.validation.refute")

_SEED = 5


@cache
def _fit() -> Any:
    study = CausalStudy(
        support.law_frame(n=403),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=support.COVARIATES),
    )
    return study.identify(LearnedRuleValue()).estimate(
        outcome_learner=support.outcome_learner(),
        treatment_learner=support.treatment_learner(),
        n_folds=5,
        cv_evaluation=True,
        simultaneous=False,
        random_state=0,
    )


def _treat(result: Any) -> np.ndarray:
    """The ``int8`` arm code of each row's realized rule, by hand from the one-hot density."""
    return np.argmax(np.asarray(result.nuisance.regimes.values[:, :, 0]), axis=1).astype(np.int8)


def _frozen(result: Any, rows: np.ndarray | None = None) -> Any:
    """The manual replay estimator: the realized rule of each original row, by hand."""
    treat = _treat(result)
    replay = copy.copy(result.estimator)
    replay.learned_rule = FrozenLearnedRule(
        result.estimator.learned_rule.name, treat if rows is None else treat[rows]
    )
    return replay


def _relearn(estimator: Any, rule: Any, rows: Any = None) -> Any:
    """Mutation: the replay that relearns the rule on the refit data."""
    return estimator


def test_no_refit_test_meets_a_learned_rule_stop() -> None:
    names = ("random_common_cause", "subset", "bootstrap_stability")
    assert refute_module.refute_refusal(_fit(), estimand=support.NAME, tests=names) is None


def test_random_common_cause_refits_hold_the_rules_and_the_folds() -> None:
    result = _fit()
    report = refute(result, estimand=support.NAME, tests=("random_common_cause",), n_replicates=2)
    (test,) = report.tests
    rng = np.random.default_rng(report.random_state)
    seeds = [repeat.seed for repeat in result.repeats]
    manual = []
    for index in range(2):
        noisy = refute_module._noise_data(result.data, rng, index, False)
        refit = _frozen(result).refit(noisy, random_state=seeds[0], frozen_seeds=seeds)
        assert np.array_equal(_treat(refit), _treat(result))
        assert [t.tolist() for _, t in refit.nuisance.folds] == [
            t.tolist() for _, t in result.nuisance.folds
        ]
        manual.append(refit[support.NAME].psi)
    assert list(test.values) == pytest.approx(manual, abs=1e-12)


def test_a_relearning_noise_refit_fails_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: a noise refit that relearns the rule leaves the hand refits."""
    result = _fit()
    held = refute(result, estimand=support.NAME, tests=("random_common_cause",), n_replicates=2)
    monkeypatch.setattr(learned, "frozen_rule_replay", _relearn)
    relearned = refute(
        result, estimand=support.NAME, tests=("random_common_cause",), n_replicates=2
    )
    assert relearned.tests[0].values != pytest.approx(held.tests[0].values, abs=1e-6)


def test_subset_refits_carry_each_kept_rows_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _fit()
    report = refute(result, estimand=support.NAME, tests=("subset",), n_replicates=3)
    (test,) = report.tests
    rng = np.random.default_rng(report.random_state)
    manual = []
    for _ in range(3):
        index, _, _ = refute_module._subset_draw(result.data, rng, 0.7)
        refit = _frozen(result, index).refit(
            result.data.subset(index),
            random_state=report.random_state,
            frozen_folds=refute_module._sliced_folds(result, index),
        )
        assert np.array_equal(_treat(refit), _treat(result)[index])
        manual.append(refit[support.NAME].psi)
    assert list(test.values) == pytest.approx(manual, abs=1e-12)
    # Mutation control: a subset refit that relearns the rule gives other values.
    monkeypatch.setattr(learned, "frozen_rule_replay", _relearn)
    relearned = refute(result, estimand=support.NAME, tests=("subset",), n_replicates=3)
    assert relearned.tests[0].values != pytest.approx(manual, abs=1e-6)


#: The measurement-error options of a four-draw run: the registered rule at the smallest
#: floor its alpha admits, and noise on the covariate the rule reads.
_MEASUREMENT: dict[str, Any] = {
    "bootstrap_measurement_error": BootstrapMeasurementError(variables=("W1",)),
    "measurement_error_rule": EmpiricalInclusionRule(alpha=0.5, minimum_draws=4),
}


@pytest.mark.parametrize(
    ("name", "options"),
    [("bootstrap_stability", {}), ("bootstrap_measurement_error", _MEASUREMENT)],
)
def test_bootstrap_refits_carry_a_duplicated_units_rule_twice(
    monkeypatch: pytest.MonkeyPatch, name: str, options: dict[str, Any]
) -> None:
    result = _fit()
    seen: list[tuple[np.ndarray, Any]] = []
    replay = learned.frozen_rule_replay

    def recording(estimator: Any, rule: Any, rows: Any = None) -> Any:
        built = replay(estimator, rule, rows)
        seen.append((np.asarray(rows), built.learned_rule))
        return built

    monkeypatch.setattr(learned, "frozen_rule_replay", recording)
    report = refute(result, estimand=support.NAME, tests=(name,), n_replicates=4, **options)
    (test,) = report.tests
    assert len(test.values) == 4 and len(seen) == 4
    treat = _treat(result)
    for rows, rule in seen:
        assert np.unique(rows).size < rows.size
        assert np.array_equal(rule.treat, treat[rows])
    # Mutation control: a resample refit that relearns the rule gives other values.
    monkeypatch.setattr(learned, "frozen_rule_replay", _relearn)
    relearned = refute(result, estimand=support.NAME, tests=(name,), n_replicates=4, **options)
    assert relearned.tests[0].values != pytest.approx(test.values, abs=1e-6)


class TestAFrozenRuleBindsToItsData:
    """X161-F5: a frozen rule holds each row's rule by position, so a replay on other data refuses.

    The same rows in another order would give each row another row's rule and a wrong value
    under the fit's own label; the fingerprint that ``freeze_learned_rule`` records catches it
    before any learner.
    """

    @staticmethod
    def _replay(frame: Any, *, fold_rules: bool = False) -> Any:
        result = _fit()
        rule = learned.freeze_learned_rule(result, fold_rules=fold_rules)
        replay = learned.frozen_rule_replay(result.estimator, rule)
        replay.outcome_learner = support.outcome_learner()
        replay.treatment_learner = support.treatment_learner()
        return replay.fit(frame, outcome="Y", treatment="A", covariates=list(support.COVARIATES))

    @pytest.mark.parametrize("fold_rules", [False, True])
    def test_the_replay_on_the_fit_s_own_frame_reproduces_it(self, fold_rules: bool) -> None:
        replay = self._replay(support.law_frame(n=403), fold_rules=fold_rules).single()
        assert replay[support.NAME].psi == _fit()[support.NAME].psi

    @pytest.mark.parametrize("order", ["reversed", "shuffled"])
    @pytest.mark.parametrize("fold_rules", [False, True])
    def test_a_replay_on_reordered_rows_refuses(self, order: str, fold_rules: bool) -> None:
        frame = support.law_frame(n=403)
        frame = (
            frame.iloc[::-1] if order == "reversed" else frame.sample(frac=1.0, random_state=1)
        ).reset_index(drop=True)
        with pytest.raises(DataError, match="by row position"):
            self._replay(frame, fold_rules=fold_rules)

    def test_the_rule_of_selected_rows_and_the_in_place_rule_bind_to_no_data(self) -> None:
        result = _fit()
        bound = learned.freeze_learned_rule(result)
        assert bound.source_fingerprint is not None
        assert bound.rows(np.arange(10)).source_fingerprint is None
        assert learned.frozen_rules_in_place(result).source_fingerprint is None

    def test_a_placebo_on_the_replay_runs_in_place(self) -> None:
        # The placebo permutes treatment on the replay's own rows, so it keeps each row in
        # place; the bound rule's refusal must not stop it (the in-place refit is unbound).
        replay = self._replay(support.law_frame(n=403)).single()
        report = refute(replay, estimand=support.NAME, tests=("placebo",), n_replicates=2)
        assert len(report.tests) == 1
