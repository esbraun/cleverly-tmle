"""An observed sample cannot rule out missing costs in a randomized arm."""

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment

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
    return CausalStudy(frame, design=design).identify(ATE(reference=0)).estimate(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
        cross_fit=False,
        random_state=seed,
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
        twin_effect = 0.25 - 1000 * 0.001
        assert low < twin_effect < high
    assert estimate.interval_scale == "skew_t"
    assert estimate.support.row == "T01.continuous"
    assert estimate.support.label == "experimental"
    assert estimate.support.reason.count(UNBOUNDED) == 1
    assert [str(w.message) for w in caught if w.category.__name__ == "OutcomeTailWarning"] == [
        UNBOUNDED
    ]
