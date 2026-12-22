"""An observed sample cannot rule out missing costs in a randomized arm."""

import re
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, skew, t
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import ATE, CausalStudy, PointTreatment, _support
from cleverly.data.causal_data import CausalData
from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataError
from cleverly.inference.delta import skew_widened_ci

UNBOUNDED = (
    "No outcome bounds were declared. Rare costs or other extreme outcomes may be absent "
    "from this sample. The interval can miss the target even when observed skew is small. "
    "Check the outcome tails against independent evidence before relying on this interval."
)


BINARY = (
    "Binary inference applies only if the population outcome can take only 0 and 1. "
    "Observed zeros and ones cannot rule out unseen costs. If other values are possible, "
    "do not rely on this interval or its support label."
)
BOUNDED = (
    "Interval support requires true population bounds fixed independently of these data. "
    "A guessed range or the sample range cannot establish them. Rare costs inside the "
    "bounds may still be absent and the interval may miss the target."
)


def _continuous(cell: int, rep: int) -> tuple[pd.DataFrame, int]:
    seq = np.random.SeedSequence([20261219, cell, rep])
    rng = np.random.default_rng(seq)
    n = 2000
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    baseline = w + 0.25 * a + 0.1 * rng.normal(size=n)
    y = baseline.copy()
    if cell == 1:
        y += a * (np.exp(3 * rng.normal(size=n) - 4.5) - 1)
    if cell == 10:
        shocks = a * rng.binomial(1, 0.001, n)
        y += 1000 * shocks - a
        assert not shocks.any()
        np.testing.assert_array_equal(y, baseline - a)
    return pd.DataFrame({"W": w, "A": a, "Y": y}), int(seq.generate_state(1)[0])


def _workflow(frame: pd.DataFrame, seed: int) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    return (
        CausalStudy(frame, design=design)
        .identify(ATE(reference=0))
        .estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
            cross_fit=False,
            random_state=seed,
        )
    )


@pytest.mark.parametrize(
    "cell,rep,expected",
    [
        (0, 0, (0.255582, 0.246525, 0.264649)),
        (1, 4, (-0.324766, -0.489546, -0.120431)),
        (10, 0, (-0.748259, -0.756959, -0.739563)),
    ],
)
def test_interval_without_declared_bounds(
    cell: int, rep: int, expected: tuple[float, float, float]
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        estimate = _workflow(*_continuous(cell, rep))["ate"]
    assert (estimate.psi, *estimate.ci) == pytest.approx(expected, abs=1e-6)
    low, high = estimate.ci
    if cell == 0:
        assert low < 0.25 < high
    else:
        assert low < high < 0  # Both centered additions preserve the positive effect.
    if cell == 10:
        assert abs(skew(estimate.influence_curve)) < 0.03
        twin_effect = 0.25 - 1000 * 0.001
        assert low < twin_effect < high
    assert estimate.interval_scale == "skew_t"
    assert estimate.support.row == "T01.continuous"
    assert estimate.support.label == "experimental"
    assert estimate.support.limits == (
        "The canonical continuous study used a bounded Beta outcome without declared bounds. "
        "It gives no assurance about unseen extremes.",
    )
    assert estimate.support.reason.count(UNBOUNDED) == 1
    assert _tail_messages(caught) == [UNBOUNDED]


def _binary_twins() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(12)
    a = rng.binomial(1, 0.5, 2000)
    y = rng.binomial(1, 0.65 - 0.25 * a)
    shocks = a * rng.binomial(1, 0.001, 2000)
    frame = pd.DataFrame({"A": a, "Y": y, "W": rng.normal(size=2000)})
    costs = frame.assign(Y=y + 1000 * shocks)
    assert shocks.sum() == 0
    pd.testing.assert_frame_equal(frame, costs)
    return frame, costs


def _binary_fit(frame: pd.DataFrame, route: str, family: Literal["auto", "binomial"]) -> Any:
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression(C=np.inf),
        "treatment_learner": LogisticRegression(C=np.inf),
        "cross_fit": False,
        "random_state": 1,
    }
    if route == "workflow":
        design = PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), outcome_family=family
        )
        return CausalStudy(frame, design=design).identify(ATE()).estimate(**options)
    estimator = TMLE(**options, family=family, estimands=("ate",))
    if route == "prebuilt":
        data = CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=["W"], family=family
        )
        return estimator.fit(data).single()
    return estimator.fit(frame, outcome="Y", treatment="A", covariates=["W"]).single()


def _tail_messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if w.category is cleverly.OutcomeTailWarning]


@pytest.mark.parametrize("route", ["direct", "workflow", "prebuilt"])
@pytest.mark.parametrize("family", ["auto", "binomial"])
def test_binary_twins_share_a_conditional_interval(
    route: str, family: Literal["auto", "binomial"]
) -> None:
    binary_truth = -0.25
    cost_truth = binary_truth + 1000 * 0.001
    for frame in _binary_twins():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimate = _binary_fit(frame, route, family)["ate"]
        assert (estimate.psi, *estimate.ci) == pytest.approx(
            (-0.256960, -0.298750, -0.213763), abs=1e-6
        )
        low, high = estimate.ci
        assert low < binary_truth < high < 0 < cost_truth
        assert estimate.support.row == "T01.binary"
        assert estimate.support.label == "supported"
        assert estimate.support.reason.count(BINARY) == 1
        assert _tail_messages(caught) == [BINARY]


@pytest.mark.parametrize("acceleration", [-0.03, 0.0, 0.03])
def test_skew_hull_extends_only_the_indicated_side(acceleration: float) -> None:
    center, se, df = -0.75, 0.2, 13
    radius = t.ppf(0.975, df) * se
    shift = acceleration * (2 * norm.ppf(0.975) ** 2 + 1) * se
    assert skew_widened_ci(center, se, df=df, acceleration=acceleration) == pytest.approx(
        (center - radius + min(shift, 0), center + radius + max(shift, 0)), abs=1e-12
    )


def _direct(
    frame: pd.DataFrame,
    seed: int,
    *,
    bounds: tuple[float, float] | None = None,
    cross_fit: bool = False,
) -> Any:
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
        estimands=("ate",),
        random_state=seed,
        q_bounds=bounds,
        cross_fit=cross_fit,
    )
    return estimator.fit(frame, outcome="Y", treatment="A", covariates=["W"]).single()


def test_no_cost_in_either_arm_is_observationally_gaussian() -> None:
    frame, seed = _continuous(10, 0)
    # Reconstruct the Gaussian twin using the same noise, without drawing any shocks.
    rng = np.random.default_rng(np.random.SeedSequence([20261219, 10, 0]))
    w = rng.normal(size=len(frame))
    a = rng.binomial(1, 0.5, len(frame))
    twin = pd.DataFrame(
        {"W": w, "A": a, "Y": (w + 0.25 * a + 0.1 * rng.normal(size=len(frame))) - a}
    )
    pd.testing.assert_frame_equal(frame, twin, check_exact=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cleverly.OutcomeTailWarning)
        observed = _direct(frame, seed)["ate"]
        gaussian = _workflow(twin, seed)["ate"]
        reversed_arm = _direct(frame.assign(A=1 - frame.A), seed)["ate"]
    assert observed.psi == pytest.approx(gaussian.psi, abs=1e-12)
    assert observed.ci == pytest.approx(gaussian.ci, abs=1e-12)
    np.testing.assert_allclose(observed.influence_curve, gaussian.influence_curve, atol=1e-12)
    assert reversed_arm.psi == pytest.approx(-observed.psi, abs=1e-8)
    assert reversed_arm.ci == pytest.approx(tuple(-x for x in observed.ci[::-1]), abs=1e-8)
    assert reversed_arm.ci[0] < 0.75 < reversed_arm.ci[1]
    assert reversed_arm.ci[0] > 0  # The true effect with costs in arm zero is -0.25.
    for e in (observed, gaussian, reversed_arm):
        assert e.support.label == "experimental"
        assert e.support.reason.count(UNBOUNDED) == 1


def test_disabling_condition_restores_silent_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_support, "_outcome_condition", lambda key: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        continuous = _workflow(*_continuous(10, 0))["ate"]
        binary = _binary_fit(_binary_twins()[1], "direct", "auto")["ate"]
    assert continuous.support.row == "T01.continuous"
    assert binary.support.row == "T01.binary"
    assert continuous.support.label == binary.support.label == "supported"
    assert UNBOUNDED not in continuous.support.reason
    assert BINARY not in binary.support.reason
    assert _tail_messages(caught) == []


def test_workflow_bounds_do_not_override_binary_detection() -> None:
    """The same observed zeros and ones could come from a score with a fixed 0-10 scale."""
    sample, _ = _binary_twins()

    def fit(family: Literal["auto", "gaussian"]) -> Any:
        design = PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), outcome_family=family
        )
        return (
            CausalStudy(sample, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression()
                if family == "gaussian"
                else LogisticRegression(),
                treatment_learner=LogisticRegression(),
                q_bounds=(0, 10),
                random_state=1,
            )
        )

    with pytest.raises(ValueError, match="q_bounds does not apply to a binary outcome"):
        fit("auto")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fit("gaussian")
    support = result["ate"].support
    assert support.row == "T02.continuous"
    assert support.reason.count(BOUNDED) == 1
    assert BINARY not in support.reason
    assert BOUNDED in " ".join(str(result.summary()).split())
    assert _tail_messages(caught) == []


def test_continuous_bounds_refusals_remain_in_force() -> None:
    frame, seed = _continuous(10, 0)
    with pytest.raises(DataError, match="observed outcomes fall outside q_bounds"):
        _direct(frame, seed, bounds=(0, 1))
    with pytest.raises(CapabilityError, match="needs a declared q_bounds"):
        _direct(frame, seed, cross_fit=True)


def _check_presentations(result: Any, condition: str, marker: str) -> None:
    estimate = result["ate"]
    support = estimate.support
    assert support.reason.count(condition) == 1
    assert estimate.to_dict()["support_reason"] == support.reason
    assert marker in repr(estimate)
    experimental = condition == UNBOUNDED
    assert ("experimental" in repr(estimate)) == experimental
    for obj in (estimate, result):
        assert list(obj.to_frame()["support_reason"]) == [support.reason]
        for detail in ("short", "full"):
            summary = obj.summary(detail=detail)
            assert ("experimental" in summary.note_codes) == experimental
            if not experimental:
                assert summary.note_codes.count("outcome_assumption") == 1
            html_text = re.sub("<[^>]*>", " ", summary.as_html())
            for output in (summary.as_text(), html_text):
                assert " ".join(output.split()).count(condition) == 1
    assert loads(dumps(result))["ate"].support == support


def test_qualified_results_survive_suppression_and_reporting() -> None:
    frame, seed = _continuous(10, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", cleverly.OutcomeTailWarning)
        continuous = _workflow(frame, seed)
        binary = _binary_fit(_binary_twins()[1], "prebuilt", "auto")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bounded = _direct(frame.assign(Y=np.tanh(frame.Y)), seed, bounds=(-1, 1), cross_fit=True)
        assert bounded["ate"].support.row == "T02.continuous"
        assert bounded["ate"].support.label == "supported"
        _check_presentations(continuous, UNBOUNDED, "rare costs possible")
        _check_presentations(binary, BINARY, "binary only, unseen costs possible")
        _check_presentations(bounded, BOUNDED, "true bounds required")
        report = continuous.assess(random_state=1)
        item = next(i for i in report.diagnostics.items if i.name == "nuisance_models")
        assert "experimental" in item.detail and UNBOUNDED in item.detail
    assert _tail_messages(caught) == []
