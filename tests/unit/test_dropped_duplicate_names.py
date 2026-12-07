"""A name that ingestion dropped as an exact copy of another covariate (X147-F13).

``CausalData`` drops a covariate that copies another one and records the pair in
``duplicate_covariates``. A modifier named by the copy reads its retained twin. A request that
would drop the copy alone (a benchmark, a calibration covariate, a C-TMLE candidate or ordering)
is refused with the twin's name, because the fit never adjusted for the copy.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly as cv
from cleverly.bases import Linear, Modifiers
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions import LearnedRule
from cleverly.interventions.learned import rule_inputs
from cleverly.methods import CollaborativeTMLEMethod
from cleverly.sensitivity import ConfounderStrengthGrid
from cleverly.sensitivity.omitted_variable import benchmark_refusal

LEARNERS = {
    "outcome_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(),
    "random_state": 0,
}


def _frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w1)))
    y = a * (1 + w1) + w2 + rng.normal(size=n)
    # ``copy`` repeats W1 and comes after it, so ingestion drops it and keeps W1.
    return pd.DataFrame({"W1": w1, "W2": w2, "copy": w1, "A": a, "Y": y})


@pytest.fixture(scope="module")
def study() -> cv.CausalStudy:
    design = cv.PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "copy"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cv.CausalStudy(_frame(), design=design)


@pytest.fixture(scope="module")
def ate(study: cv.CausalStudy) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.estimate(cv.ATE(), cross_fit=False, **LEARNERS)


def _contrast(study: cv.CausalStudy, modifier: str) -> Any:
    estimand = cv.ConditionalContrast(
        Modifiers([modifier], domains={modifier: (-4.0, 4.0)}), model=Linear([modifier])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(estimand).estimate(cross_fit=False, **LEARNERS)


def test_the_data_records_the_copy_and_its_twin(ate: Any) -> None:
    assert ate.data.duplicate_covariates == (("copy", "W1"),)
    assert "copy" not in ate.data.covariate_names


def test_a_modifier_named_by_the_copy_reads_its_twin(study: cv.CausalStudy) -> None:
    twin = _contrast(study, "W1").to_frame()["psi"].to_numpy()
    copied = _contrast(study, "copy").to_frame()["psi"].to_numpy()
    # Nonzero witness: the slope on W1 is about 1 by construction, so a reader that fell back to
    # another column or to zero would not match.
    assert twin[1] == pytest.approx(1.0, abs=0.3)
    np.testing.assert_allclose(copied, twin, rtol=1e-12)
    other = _contrast(study, "W2").to_frame()["psi"].to_numpy()
    assert not np.allclose(other, twin)


def test_a_benchmark_of_the_twin_is_refused_when_the_projection_reads_the_copy(
    study: cv.CausalStudy,
) -> None:
    result = _contrast(study, "copy")
    refusal = benchmark_refusal(result, ["W1"])
    assert refusal is not None
    assert "W1" in refusal.condition
    assert benchmark_refusal(result, ["W2"]) is None


def test_a_benchmark_of_the_copy_names_its_twin(ate: Any) -> None:
    with pytest.raises(
        DataError, match=r"'copy' was dropped at ingestion as an exact copy of 'W1'"
    ):
        ate.sensitivity.benchmark(covariates=["copy"])


def test_a_calibration_covariate_of_the_copy_names_its_twin(ate: Any) -> None:
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.5), outcome=(0.0, 0.5))
    with pytest.raises(ValueError, match=r"'copy' was dropped .* exact copy of 'W1'; name 'W1'"):
        ate.sensitivity.simulated_confounding(grid=grid, benchmark_covariates=["copy"])


@pytest.mark.parametrize(
    ("argument", "method"),
    [
        ("ordering", CollaborativeTMLEMethod(strategy="ordered", ordering=("W1", "W2", "copy"))),
        ("candidates", CollaborativeTMLEMethod(strategy="discrete", candidates=(("copy", "W2"),))),
    ],
)
def test_a_collaborative_search_naming_the_copy_names_its_twin(
    study: cv.CausalStudy, argument: str, method: CollaborativeTMLEMethod
) -> None:
    with pytest.raises(ValueError, match=rf"{argument} names \['copy'\].*'copy' copies 'W1'"):
        study.estimate(cv.ATE(), method=method, cross_fit=False, **LEARNERS)


def _rule_fit(modifier: str) -> Any:
    rule = LearnedRule(loss="ep", modifiers=Modifiers([modifier], domains={modifier: (-4.0, 4.0)}))
    engine = TMLE(
        learned_rule=rule,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=2,
        q_bounds=(-20.0, 20.0),
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = engine.fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "copy"])
    # A learned-rule fit reports one result per intermediate level; this one has a single level.
    (result,) = fitted.results.values()
    return result


def test_a_learned_rule_on_the_copy_is_the_rule_on_its_twin() -> None:
    twin = _rule_fit("W1")
    copied = _rule_fit("copy")
    psi = copied.to_frame()["psi"].to_numpy()
    np.testing.assert_allclose(psi, twin.to_frame()["psi"].to_numpy(), rtol=1e-12)
    # Nonzero witness: a rule on W2 reads other values and learns another rule.
    assert not np.allclose(psi, _rule_fit("W2").to_frame()["psi"].to_numpy())
    # The rule reads W1 through the copy, so a benchmark that drops W1 is refused.
    refusal = benchmark_refusal(copied, ["W1"])
    assert refusal is not None
    assert "W1" in refusal.condition
    assert benchmark_refusal(copied, ["W2"]) is None


def test_a_rule_that_reads_the_copy_reads_its_twin() -> None:
    rule = LearnedRule(loss="ep", modifiers=Modifiers(["copy"], domains={"copy": (-4.0, 4.0)}))
    assert rule_inputs(rule, ["W1", "W2"]) == ()
    assert rule_inputs(rule, ["W1", "W2"], {"copy": "W1"}) == ("W1",)


def test_a_rule_naming_the_copy_beside_its_twin_is_refused_by_name() -> None:
    rule = LearnedRule(
        loss="ep",
        modifiers=Modifiers(["W1", "copy"], domains={"W1": (-4.0, 4.0), "copy": (-4.0, 4.0)}),
    )
    engine = TMLE(
        learned_rule=rule,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=(-20.0, 20.0),
        random_state=0,
    )
    with pytest.raises(CapabilityError, match=r"'copy' copies 'W1'"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine.fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "copy"])


def test_the_optimal_rule_benchmark_drops_the_copy_with_its_twin() -> None:
    from cleverly.sensitivity import omitted_variable as ov

    domains = {"copy": (-4.0, 4.0), "W2": (-4.0, 4.0)}
    rule = LearnedRule(loss="ep", modifiers=Modifiers(["copy", "W2"], domains=domains))
    short = ov._short_optimal_estimator(TMLE(learned_rule=rule), ("W1",), {"copy": "W1"})
    assert tuple(short.learned_rule.modifiers.columns) == ("W2",)
    kept = ov._short_optimal_estimator(TMLE(learned_rule=rule), ("W2",), {"copy": "W1"})
    assert tuple(kept.learned_rule.modifiers.columns) == ("copy",)
