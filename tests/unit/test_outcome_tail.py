"""An observed sample cannot rule out missing costs in a randomized arm."""

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, skew, t
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.data.causal_data import CausalData
from cleverly.estimators import TMLE
from cleverly.inference.delta import skew_widened_ci

UNBOUNDED = (
    "No outcome bounds were declared. Rare costs or other extreme outcomes may be absent "
    "from this sample. The interval can miss the target even when observed skew is small. "
    "Check the outcome tails against independent evidence before relying on this interval."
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
        (0, 0, (0.255582, 0.246553, 0.264620)),
        (1, 4, (-0.324767, -0.489481, -0.120827)),
        (10, 0, (-0.748260, -0.756970, -0.739552)),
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
        assert low < high < 0 < 0.25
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
            (-0.256960, -0.298686, -0.213830), abs=1e-6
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
