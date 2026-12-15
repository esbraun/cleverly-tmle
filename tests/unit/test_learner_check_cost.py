"""The learner checks state their refits' cost before they run (X179-F1).

``result.diagnostics.learners()`` prices every refitting check from the refit preview each
engine defines beside its ``refit``, before the first check runs. A plan states each check's
default-library candidate fits (and their time, once the cost model prices them), and a run
whose default-library refits pass the cost line warns once before any check. The tests price
with a fake cost model, as ``test_cost_warning.py`` does, so they hold whatever the
calibrated constants are.
"""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, CostWarning, PointTreatment
from cleverly.learners import GLM, _cost
from cleverly.learners._cost import Boosting, MemberCost
from cleverly.validation import _learner_assessment as assessment
from cleverly.validation import _learner_cost


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _fit(random_state: int | None = 1) -> Any:
    rng = np.random.default_rng(4)
    n = 800
    w = rng.standard_normal((n, 2))
    a = (rng.uniform(size=n) < _expit(0.4 * w[:, 0])).astype(int)
    y = (rng.uniform(size=n) < _expit(-0.2 + 0.5 * a + 0.5 * w[:, 1])).astype(float)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=["W1", "W2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            ATE(),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=random_state,
        )


@pytest.fixture(scope="module")
def fit() -> Any:
    return _fit()


def _fake_costs(log_c: float) -> dict[tuple[str, str], MemberCost]:
    per_cell = float(np.exp(log_c))
    model = MemberCost(cpu=Boosting(f0=0.0, f1=0.0, a=(0.0,) * 4, b=(per_cell,) * 4))
    return {(m, t): model for m in _cost.DEFAULT_MEMBERS for t in ("classification", "regression")}


def _library_fits(record: Any) -> int:
    return sum(row.priced_fits + row.unpriced_fits for row in record.rows)


def _fresh_library_fits(result: Any) -> int:
    """The default-library candidate fits of one fit with every learner at the library.

    Counted by the engine's own fit preview on a copy of the fit's estimator, a path the
    checks' pricing does not take (it prices the refit preview of each swap set).
    """
    estimator = copy.copy(result.estimator)
    estimator.outcome_learner = None
    estimator.treatment_learner = None
    return _library_fits(estimator._planned_fits(result.data))


def test_the_plan_states_the_swaps_default_library_fits(fit: Any) -> None:
    planned = fit.diagnostics.learners(plan_only=True)
    swaps = planned["swaps"]
    expected = assessment.SWAP_SEEDS * _fresh_library_fits(fit)
    assert expected > 0
    # Pricing the baseline (logistic learners) in place of the swapped set gives 0.
    assert swaps.values["default_library_fits"] == expected
    assert f"{expected:,} candidate fits of the default learner library" in swaps.reading
    # The fit's own learners carry no library fit, so drift states nothing.
    assert "default_library_fits" not in planned["drift"].values
    assert planned.cost is not None and planned.cost.startswith("The checks' refits make")


@pytest.mark.parametrize("seeded", [True, False])
def test_drift_is_priced_at_its_upper_bound(seeded: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    fit = _fit(1 if seeded else None)
    library = copy.copy(fit.estimator)
    library.outcome_learner = None
    library.treatment_learner = None
    monkeypatch.setattr(assessment, "_base_estimator", lambda result: library)
    planned = fit.diagnostics.learners(checks=("drift",), plan_only=True)
    shares = len(assessment.DRIFT_SHARES)
    unseeded = 0 if seeded else 1
    assert (assessment._fit_seed(fit) is None) is not seeded
    expected = (shares * assessment.DRIFT_MAX_DRAWS + unseeded) * _fresh_library_fits(fit)
    assert planned["drift"].values["default_library_fits"] == expected
    assert "up to about" in planned["drift"].reading


def test_a_long_request_warns_before_any_check(fit: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(0.0))
    ran: list[str] = []
    original = assessment._calibration_check

    def calibration(*args: Any, **kwargs: Any) -> Any:
        ran.append("calibration")
        return original(*args, **kwargs)

    def refit(*args: Any, **kwargs: Any) -> Any:
        ran.append("refit")
        raise AssertionError("a refit ran before the cost warning")

    monkeypatch.setattr(assessment, "_calibration_check", calibration)
    monkeypatch.setattr(assessment, "_refit", refit)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        with pytest.raises(CostWarning) as caught:
            fit.diagnostics.learners(checks=("calibration", "swaps"), random_state=0)
    assert ran == []
    text = str(caught.value)
    assert "alternatives=" in text and "checks=" in text and "plan_only=True" in text


def test_the_warning_is_one_and_comes_only_with_library_refits(
    fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(0.0))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        report = fit.diagnostics.learners(
            checks=("swaps",), alternatives={"glm": GLM()}, random_state=0
        )
    assert not [item for item in seen if issubclass(item.category, CostWarning)]
    assert "default_library_fits" not in report["swaps"].values
    assert report.cost is None


def test_a_priced_plan_states_time_and_never_warns(
    fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        planned = fit.diagnostics.learners(checks=("swaps",), plan_only=True)
    swaps = planned["swaps"]
    assert "a wall time of" in swaps.reading
    assert (
        swaps.values["default_library_wall_hours_low"] <= swaps.values["default_library_wall_hours"]
    )


def test_the_cost_is_printed_in_the_summary_and_the_combined_report(fit: Any) -> None:
    planned = fit.diagnostics.learners(plan_only=True)
    assert planned.cost is not None
    text = " ".join(str(planned.summary()).split())
    assert "The checks' refits make" in text
    from cleverly.assessment import _learners_item

    row = _learners_item(planned, fit)
    assert "candidate fits of the default learner library" in row.detail


def test_a_preview_that_raises_reads_not_priced(fit: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("preview broke")

    built = assessment._swap_sets(fit, None)
    monkeypatch.setattr(type(built.sets["GLM"]), "_planned_refit", broken)
    price = _learner_cost.price_checks(
        fit,
        ["swaps"],
        estimand=next(iter(fit.estimates)),
        seeds={"swaps": 0},
        alternatives=None,
        n_replicates=None,
        reassignment=None,
    )["swaps"]
    assert price.parts == ()
    assert all("is not priced (TypeError: preview broke)" in text for text in price.not_priced)
