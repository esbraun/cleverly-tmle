"""A negative-control outcome that the adjustment set determines (X172-F10).

Such a control has an adjusted contrast of 0 by construction, so its estimate and standard
error are both rounding error and their ratio printed a z near 8. The default kind now refuses
an exact degeneracy before any refit (a control equal to an adjustment column, a constant, or a
linear residual share below ``1e-8``), and the control fit's Wald test withholds a z whose
standard error is at rounding scale, which also covers nonlinear functions a flexible learner
fits exactly and controls at every node of a repeated outcome.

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
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import ATE, CausalStudy, PointTreatment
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
    refusal = refute_refusal(
        result, estimand="ate", tests=NCO, negative_control_outcome=values
    )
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
