"""Focused contracts for the stacked MAR natural-course comparator study."""

from __future__ import annotations

import numpy as np

from tests.studies import canonical_mar_natural_course_cvtmle as study


def test_the_reference_payload_serializes_the_fitted_predictions_and_folds() -> None:
    frame, _ = study.draw_scenario(study.SCENARIO, 200, 0)
    result = study.fit_cleverly(frame)
    sample = study.reference_sample(frame, result, scenario=study.SCENARIO, replicate=0)

    expected_q = result.nuisance.scaler.unscale_levels(result.nuisance.outcome.observed)
    expected_pi = result.nuisance.missingness_at_realised_arm(result.data.treatment)
    np.testing.assert_array_equal(sample["qn"], expected_q)
    np.testing.assert_array_equal(sample["pin"], expected_pi)
    np.testing.assert_array_equal(sample["fold"], result.nuisance.folds.assignment)
    assert set(sample["A"]) == {0.0, 1.0}
    assert set(sample["fold"]) == set(range(10))


def test_the_r_adapter_selects_the_population_mean_with_supplied_predictions() -> None:
    def spaceless(text: str) -> str:
        return "".join(text.split())

    runner = study.STUDY.artifacts / "run_study.R"
    source = spaceless(runner.read_text(encoding="utf-8"))
    for argument in (
        "Y = frame$Y",
        "A = rep(1, n)",
        "W = data.frame(A_original = frame$A, W = frame$W)",
        "Delta = frame$Delta",
        "Q = cbind(frame$qn, frame$qn)",
        "g1W = rep(1, n)",
        "pDelta1 = cbind(frame$pin, frame$pin)",
        'family = "binomial"',
        'fluctuation = "logistic"',
        "Qbounds = c(0, 1)",
        "gbound = c(0.01, 1)",
        "alpha = 0.9995",
        "cvQinit = FALSE",
        "prescreenW.g = FALSE",
        "target.gwt = FALSE",
        "B = 1",
        "evalATT = FALSE",
        "fit$estimates$EY1$var.psi",
        "fit$estimates$EY1$CI",
    ):
        assert spaceless(argument) in source, argument
    assert spaceless("A = frame$A") not in source
