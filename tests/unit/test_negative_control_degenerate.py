"""A negative-control outcome that the adjustment set determines (X172-F10).

Such a control has an adjusted contrast of 0 by construction, so its estimate and standard
error are both rounding error and their ratio printed a z near 8. The default kind now refuses
an exact degeneracy before any refit (a control equal to an adjustment column, a constant, or a
linear residual share below ``1e-8``), and the control fit's Wald test withholds a z whose
standard error is at rounding scale, which also covers nonlinear functions a flexible learner
fits exactly and controls at every node of a repeated outcome.

A rounding-scale standard error does not show what determines the control (X191). A control
computed from the treatment gives one too, beside an estimate far from 0, so the text claims a zero
contrast for no such control.

The witnesses that must run are as important as the refusals: a control that is mostly the
adjustment set but carries a little of the unmeasured cause still detects the bias, and the
pre-treatment floor of 0.01 would refuse it.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import (
    ATE,
    CausalStudy,
    ConditionalContrast,
    PointTreatment,
)
from cleverly.bases import Linear, Modifiers
from cleverly.exceptions import CapabilityError
from cleverly.validation import planned_refits, refute
from cleverly.validation.refute import _control_residual_reason, refute_refusal

N = 2000
NCO = ("negative_control_outcome",)


def _law() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """A point law with an unmeasured ``U`` that drives the treatment."""
    rng = np.random.default_rng(3)
    w = rng.normal(size=(N, 3))
    u = rng.normal(size=N)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.4 * w[:, 0] + u))))
    y = a + w[:, 0] + u + rng.normal(size=N)
    frame = pd.DataFrame(w, columns=["W1", "W2", "W3"]).assign(A=a, Y=y)
    return frame, w, u


class _Counting(LinearRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


def _fit(frame: pd.DataFrame, *, cross_fit: bool, learner: Any = None) -> Any:
    options: dict[str, Any] = {"cross_fit": cross_fit, "random_state": 1}
    if cross_fit:
        options["q_bounds"] = (float(frame["Y"].min()) - 1.0, float(frame["Y"].max()) + 1.0)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            ATE(),
            outcome_learner=learner if learner is not None else LinearRegression(),
            treatment_learner=LogisticRegression(),
            **options,
        )


def _control_test(result: Any, control: np.ndarray, **request: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result, tests=NCO, negative_control_outcome=control, random_state=0, **request
        )
    return report["negative_control_outcome"]


@pytest.fixture(scope="module")
def law() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    return _law()


@pytest.mark.parametrize("cross_fit", [False, True])
@pytest.mark.parametrize("control", ["column", "combination", "constant"])
def test_an_exact_degeneracy_refuses_before_any_refit(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray], cross_fit: bool, control: str
) -> None:
    frame, w, _ = law
    values = {
        "column": w[:, 0],
        "combination": 2.0 * w[:, 0] - w[:, 2],
        "constant": np.ones(N),
    }[control]
    result = _fit(frame, cross_fit=cross_fit, learner=_Counting())
    refusal = refute_refusal(result, estimand="ate", tests=NCO, negative_control_outcome=values)
    assert refusal is not None
    assert "0 by construction" in refusal.message() or "function of" in refusal.message()
    _Counting.fits = 0
    with pytest.raises(CapabilityError) as caught:
        refute(result, tests=NCO, negative_control_outcome=values, random_state=0)
    assert caught.value.refusal.message() == refusal.message()
    assert _Counting.fits == 0
    with pytest.raises(CapabilityError) as planned:
        planned_refits(result, tests=NCO, negative_control_outcome=values, random_state=0)
    assert planned.value.refusal.message() == refusal.message()


@pytest.mark.parametrize("cross_fit", [False, True])
def test_a_control_mostly_in_the_adjustment_set_still_detects_bias(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray], cross_fit: bool
) -> None:
    frame, w, u = law
    informative = w[:, 0] + 0.05 * u
    valid = w[:, 0] + 0.05 * np.random.default_rng(9).normal(size=N)
    result = _fit(frame, cross_fit=cross_fit)
    assert abs(_control_test(result, informative).statistic) > 4.0
    assert abs(_control_test(result, valid).statistic) < 3.0
    # Mutation control: the pre-treatment floor of 0.01 would have refused the informative
    # control, whose residual share is about 0.0025.
    assert _control_residual_reason(informative, w, 0.01) is not None


@pytest.mark.parametrize("kind", [None, "pre_treatment"])
def test_a_nonlinear_exact_function_withholds_the_z(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray], kind: str | None
) -> None:
    # W1 * W2 passes the linear residual check, and a quadratic learner fits it exactly.
    frame, w, _ = law
    learner = make_pipeline(PolynomialFeatures(2), LinearRegression())
    result = _fit(frame, cross_fit=False, learner=learner)
    test = _control_test(result, w[:, 0] * w[:, 1], negative_control_kind=kind)
    assert np.isnan(test.statistic)
    assert test.passed is None
    assert "rounding scale" in test.withheld
    assert "rounding scale" in test.detail
    assert "equals its no-effect value up to rounding" in test.withheld
    assert (
        "the adjustment set determines gives this result when the model fits it exactly"
        in test.withheld
    )


#: What no text may claim of a control that the treatment enters.
_FALSE_CLAIMS = (
    "the adjustment set determines the control",
    "0 by construction",
    "no-effect value up to rounding",
)


def _texts(result: Any, control: np.ndarray, **request: Any) -> tuple[Any, str]:
    """The control's test, and its detail and both summaries as one unwrapped text."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result, tests=NCO, negative_control_outcome=control, random_state=0, **request
        )
    pieces = (
        report.tests[0].detail,
        str(report.summary()),
        str(report.summary(detail="full")),
    )
    return report.tests[0], " ".join(" ".join(pieces).split())


def test_a_control_computed_from_the_treatment_is_not_called_a_zero_contrast(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    frame, w, _ = law
    control = 2.0 * w[:, 0] + 3.0 * frame["A"].to_numpy()
    test, text = _texts(_fit(frame, cross_fit=False), control)
    assert test.values[0] == pytest.approx(3.0, abs=1e-9)
    assert np.isnan(test.statistic)
    assert test.passed is None
    assert "+3" in test.detail
    # The detail and the summary give the same reason, and it agrees with the +3 beside it.
    assert test.withheld in test.detail
    assert text.count("The estimate is not at its no-effect value") == 3
    assert "a control computed from the treatment" in test.withheld
    assert not [claim for claim in _FALSE_CLAIMS if claim in text]


def test_the_same_control_cross_fitted_keeps_its_z(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    # The logistic fluctuation leaves a small residual, so the guard does not apply.
    frame, w, _ = law
    control = 2.0 * w[:, 0] + 3.0 * frame["A"].to_numpy()
    test, text = _texts(_fit(frame, cross_fit=True), control)
    assert test.values[0] == pytest.approx(3.0, abs=1e-2)
    assert test.statistic > 4.0
    assert not [claim for claim in _FALSE_CLAIMS if claim in text]


def test_a_variable_control_linked_to_the_treatment_is_still_tested(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    frame, w, _ = law
    noise = np.random.default_rng(4).normal(size=N)
    control = 2.0 * w[:, 0] + 3.0 * frame["A"].to_numpy() + noise
    test = _control_test(_fit(frame, cross_fit=False), control)
    assert test.statistic > 4.0
    assert test.withheld == "" or "rounding" not in test.withheld


def test_a_nearly_exact_fit_gets_neither_reading(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    # A light penalty leaves an error of about 1e-8 of the control's spread in the estimate, so
    # the estimate is neither at 0 up to rounding nor evidence that the treatment enters.
    frame, w, _ = law
    learner = make_pipeline(PolynomialFeatures(2), Ridge(alpha=4e-4))
    test, text = _texts(_fit(frame, cross_fit=False, learner=learner), w[:, 1] * w[:, 2])
    assert np.isnan(test.statistic)
    assert "rounding scale" in test.withheld
    assert "no-effect value" not in test.withheld
    assert not [claim for claim in _FALSE_CLAIMS if claim in text]


def test_a_projection_coefficient_makes_no_claim_about_rows(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    # The control A * W1 differs between the arms by W1, and its slope on W1 is exactly 1.
    frame, w, _ = law
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CausalStudy(frame, design=design).estimate(
            ConditionalContrast(Modifiers(["W1"]), model=Linear(["W1"])),
            outcome_learner=make_pipeline(PolynomialFeatures(2), LinearRegression()),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            random_state=1,
        )
    control = frame["A"].to_numpy() * w[:, 0]
    test, text = _texts(result, control, estimand="cate_projection[W1]")
    assert test.values[0] == pytest.approx(1.0, abs=1e-9)
    assert "The estimate is not at its no-effect value" in test.withheld
    assert "row" not in test.withheld
    assert not [claim for claim in _FALSE_CLAIMS if claim in text]


@pytest.mark.parametrize("control", ["treatment_moved_covariate", "baseline"])
def test_a_panel_names_the_baseline_covariates_only(control: str) -> None:
    """Treatment can move a time-varying covariate, so only the baseline forces a 0 contrast."""
    from cleverly.longitudinal import LTMLE

    rng = np.random.default_rng(0)
    n = 600
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.5 * w))).astype(float)
    l2 = w + 2.0 * a1
    a2 = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.3 * l2))).astype(float)
    y = 0.5 * a1 + 0.5 * a2 + w + rng.normal(size=n)
    frame = pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})
    learner = make_pipeline(PolynomialFeatures(2), LinearRegression())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = LTMLE(
            {"always": 1, "never": 0},
            reference="never",
            outcome_learner=learner,
            pseudo_learner=learner,
            treatment_learner=LogisticRegression(max_iter=1000),
            n_folds=1,
            simultaneous=False,
            random_state=3,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
        )
    name = next(name for name in result.estimates if name.startswith("ate"))
    moved = control == "treatment_moved_covariate"
    test, _ = _texts(result, l2 if moved else w**2, estimand=name)
    assert np.isnan(test.statistic)
    assert "the adjustment set" not in test.withheld
    if moved:
        # The adjustment set holds L2, and the contrast of L2 is 2.
        assert test.values[0] == pytest.approx(2.0, abs=1e-6)
        assert "from a covariate measured after treatment" in test.withheld
        assert "up to rounding" not in test.withheld
    else:
        assert test.values[0] == pytest.approx(0.0, abs=1e-8)
        assert (
            "the baseline covariates determine gives this result when the model fits it exactly"
            in test.withheld
        )


def test_the_reading_follows_the_distance_from_the_null() -> None:
    from cleverly.validation.refute import _degenerate_control_reason

    at, between, away = (
        _degenerate_control_reason(distance, 1000.0, panel=False)
        for distance in (-1e-6, 1e-4, -1e-2)
    )
    assert "up to rounding" in at
    assert "no-effect value" not in between
    assert "not at its no-effect value" in away


def test_the_guard_reads_a_ratio_on_its_own_scale(
    law: tuple[pd.DataFrame, np.ndarray, np.ndarray],
) -> None:
    from cleverly.validation.refute import _rounding_scale_se

    class _Estimate:
        transform = None
        scale = "ratio"

    class _Difference:
        transform = None
        scale = "difference"

    control = 1000.0 * law[1][:, 0]
    assert _rounding_scale_se(_Estimate(), 1e-12, control)
    assert not _rounding_scale_se(_Estimate(), 1e-3, control)
    # On a difference the control's units set the scale: 1e-6 is rounding at sd 1000.
    assert _rounding_scale_se(_Difference(), 1e-6, control)
    assert not _rounding_scale_se(_Difference(), 1e-3, control)


def test_a_baseline_control_at_every_node_withholds_the_z() -> None:
    """A repeated outcome holds one control value per node, which the preflight does not read;
    the Wald guard catches a baseline column copied to every node."""
    from cleverly.longitudinal import LTMLE, Repeated

    rng = np.random.default_rng(0)
    n = 600
    w = rng.normal(size=n)
    a1 = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.5 * w))).astype(float)
    l2 = rng.normal(size=n) + 0.5 * w + 0.5 * a1
    a2 = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.8 * l2))).astype(float)
    y1 = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.5 + 0.4 * a1 + 0.3 * w)))).astype(float)
    y2 = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.5 + 0.4 * a2 + 0.3 * l2)))).astype(float)
    frame = pd.DataFrame({"W": w, "A1": a1, "Y1": y1, "L2": l2, "A2": a2, "Y2": y2})
    estimator = LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=1,
        simultaneous=False,
        random_state=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(
            frame,
            outcome=Repeated(["Y1", "Y2"]),
            treatment=["A1", "A2"],
            baseline=["W"],
            time_varying=[[], ["L2"]],
        )
        report = refute(
            result,
            estimand="ate_regimen[never vs always @ t=2]",
            tests=NCO,
            negative_control_outcome=np.column_stack([w, w]),
            random_state=1,
        )
    test = report["negative_control_outcome"]
    assert np.isnan(test.statistic)
    assert "rounding scale" in test.withheld
