"""A name that ingestion dropped as an exact copy of another covariate (X147-F13).

``CausalData`` drops a covariate that copies another one and records the pair in
``duplicate_covariates``. The fit never adjusts for the copy, so a request that names it (a
modifier, a learned rule's modifier, a benchmark, a calibration covariate, a C-TMLE candidate or
ordering, a measurement-error variable) is refused with the retained twin's name rather than as an
unknown column. A stratum declared by the copy is read through the twin, so the rules that hold a
stratum covariate fixed (the stratum benchmark refusal, the measurement-error strata hold) apply to
the twin too.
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
from cleverly.data import CausalData
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions import LearnedRule
from cleverly.methods import CollaborativeTMLEMethod
from cleverly.sensitivity import ConfounderStrengthGrid
from cleverly.validation.refute import (
    BootstrapMeasurementError,
    _held_strata,
    _perturb_measurement_error,
    _validate_measurement_error_eligibility,
)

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


def test_a_modifier_named_by_the_copy_names_its_twin(study: cv.CausalStudy) -> None:
    with pytest.raises(DataError, match=r"exact duplicate of 'W1'; declare 'W1'"):
        _contrast(study, "copy")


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


def _rule_engine(*modifiers: str) -> TMLE:
    domains = dict.fromkeys(modifiers, (-4.0, 4.0))
    rule = LearnedRule(loss="ep", modifiers=Modifiers(list(modifiers), domains=domains))
    return TMLE(
        learned_rule=rule,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=(-20.0, 20.0),
        random_state=0,
    )


@pytest.mark.parametrize("modifiers", [("copy",), ("W1", "copy")])
def test_a_learned_rule_on_the_copy_names_its_twin(modifiers: tuple[str, ...]) -> None:
    with pytest.raises(CapabilityError, match=r"'copy' copies 'W1'"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _rule_engine(*modifiers).fit(
            _frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "copy"]
        )


def _strata_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, n).astype(float)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w - s)))
    y = a * (1 + s) + w + s + rng.normal(size=n)
    # ``S_copy`` repeats S and comes after it, so ingestion keeps S; the strata name the copy.
    return pd.DataFrame({"S": s, "W": w, "S_copy": s, "A": a, "Y": y})


def _strata_data() -> CausalData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(
            _strata_frame(),
            outcome="Y",
            treatment="A",
            covariates=("S", "W", "S_copy"),
            strata=("S_copy",),
        )


def test_a_stratum_declared_by_the_copy_is_carried_by_its_twin() -> None:
    data = _strata_data()
    assert data.duplicate_covariates == (("S_copy", "S"),)
    assert data.strata_covariates == ("S_copy", "S")


@pytest.fixture(scope="module")
def stratified() -> Any:
    design = cv.PointTreatment(
        outcome="Y", treatment="A", adjustment=("S", "W", "S_copy"), strata=("S_copy",)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = cv.CausalStudy(_strata_frame(), design=design)
        return study.estimate(cv.ATE(), cross_fit=False, **LEARNERS)


def test_a_stratum_benchmark_of_the_twin_is_refused(stratified: Any) -> None:
    # Mutation: reading the strata by their declared names alone lets this refit run and pool
    # the stratum's regressions, though the twin carries the stratum's values.
    with pytest.raises(CapabilityError, match=r"without 'S', which this fit's strata read"):
        stratified.sensitivity.benchmark(covariates=["S"], estimand="ate[S_copy=1.0]")
    # Control: the twin stays a valid benchmark on the marginal value.
    assert stratified.sensitivity.benchmark(covariates=["S"]) is not None


def test_measurement_error_holds_the_twin_of_a_stratum() -> None:
    data = _strata_data()
    declaration = BootstrapMeasurementError(variables=("S", "W"))
    moved = _perturb_measurement_error(data, declaration, seed=2)
    s, w = data.covariate_names.index("S"), data.covariate_names.index("W")
    # Mutation: holding the declared strata names alone would perturb S, the stratum's values.
    np.testing.assert_array_equal(moved.covariates[:, s], data.covariates[:, s])
    np.testing.assert_array_equal(moved.strata, data.strata)
    # Control: the other variable is perturbed.
    assert np.any(moved.covariates[:, w] != data.covariates[:, w])
    # The report names the held twin among the strata variables.
    assert _held_strata(data, declaration) == ("S",)


def test_a_measurement_error_variable_of_the_copy_names_its_twin(ate: Any) -> None:
    declaration = BootstrapMeasurementError(variables=("copy",))
    with pytest.raises(CapabilityError, match=r"'copy' was dropped .* exact copy of 'W1'"):
        _validate_measurement_error_eligibility(ate, declaration, n_replicates=2)


@pytest.fixture(scope="module")
def categorical() -> Any:
    rng = np.random.default_rng(1)
    n = 600
    c = rng.choice(["a", "b", "c"], n)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    y = a + w + (c == "b") + rng.normal(size=n)
    # ``C_copy`` repeats the categorical C, so ingestion drops its indicators one by one.
    frame = pd.DataFrame({"C": c, "W": w, "C_copy": c, "A": a, "Y": y})
    design = cv.PointTreatment(outcome="Y", treatment="A", adjustment=("C", "W", "C_copy"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = cv.CausalStudy(frame, design=design)
        return study.estimate(cv.ATE(), cross_fit=False, **LEARNERS)


def test_a_benchmark_of_a_categorical_copy_names_its_twin(categorical: Any) -> None:
    # Mutation: keying the pairs by the dropped indicators reads 'C_copy' as unknown.
    with pytest.raises(DataError, match=r"'C_copy' was dropped .* exact copy of 'C'"):
        categorical.sensitivity.benchmark(covariates=["C_copy"])


def test_a_calibration_covariate_of_a_categorical_copy_names_its_twin(categorical: Any) -> None:
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.5), outcome=(0.0, 0.5))
    with pytest.raises(ValueError, match=r"'C_copy' was dropped .* exact copy of 'C'; name 'C'"):
        categorical.sensitivity.simulated_confounding(grid=grid, benchmark_covariates=["C_copy"])
