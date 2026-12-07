"""The priced count of the default learner library's fits (X138 part A).

``planned_fits`` records each default-library candidate fit by its training rows, and
:meth:`PlanBuilder.build` prices them at the role's design widths with
:mod:`cleverly.learners._cost`.  These tests pin the bookkeeping with a fake cost model, so they
hold whatever the calibrated constants are.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from cleverly._planned_fits import Count, PlanBuilder, count_learner
from cleverly.learners import SuperLearner, _cost
from cleverly.learners._cost import SPREAD, MemberCost


@pytest.fixture
def linear_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every member and task costs ``rows * width / 1e6`` seconds."""
    model = MemberCost(log_c=float(np.log(1e-6)), a=1.0, b=1.0)
    costs = {(m, t): model for m in _cost.DEFAULT_MEMBERS for t in ("classification", "regression")}
    monkeypatch.setattr(_cost, "COSTS", costs)


def _binary(n: int) -> np.ndarray:
    return (np.arange(n) % 2).astype(float)


def test_a_default_ensemble_records_each_members_fits_by_rows() -> None:
    count = count_learner(SuperLearner(task="classification", n_folds=5), _binary(1000))
    for member in _cost.DEFAULT_MEMBERS:
        assert count.sizes[(member, "classification", 800)] == 5
        assert count.sizes[(member, "classification", 1000)] == 1
    assert count.unpriced == 0


def test_an_explicit_library_is_not_recorded() -> None:
    from sklearn.linear_model import LogisticRegression

    count = count_learner(SuperLearner(library=[LogisticRegression()]), _binary(1000))
    assert not count.sizes
    assert count.unpriced == 0


def test_one_vs_rest_records_one_ensemble_per_level() -> None:
    target = (np.arange(900) % 3).astype(float)
    count = count_learner(SuperLearner(task="classification", n_folds=3), target)
    assert sum(count.sizes.values()) == 3 * len(_cost.DEFAULT_MEMBERS) * 4


def test_sizes_multiply_and_never_add_rows() -> None:
    one = Count(fits=1, sizes=Counter({("random_forest", "regression", 100): 2}))
    total = Count()
    total.add(one, times=3)
    total.add(one)
    assert total.sizes == Counter({("random_forest", "regression", 100): 8})
    assert one.scaled(5).sizes[("random_forest", "regression", 100)] == 10


@pytest.mark.usefixtures("linear_costs")
def test_build_prices_rows_at_the_role_width_range() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 1000): 2}))
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    row = builder.build("realized", widths={"outcome_learner": (10, 30)}).rows[0]
    assert row.core_seconds == pytest.approx(
        (2 * 1000 * 20 / 1e6, 2 * 1000 * 10 / 1e6 / SPREAD, 2 * 1000 * 30 / 1e6 * SPREAD)
    )
    assert row.unpriced_fits == 0


@pytest.mark.usefixtures("linear_costs")
def test_a_role_with_no_width_is_counted_unpriced() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("lasso", "classification", 500): 6}))
    builder.add("treatment_learner", "per fold", "SuperLearner", count)
    plan = builder.build("realized", widths={})
    assert plan.rows[0].core_seconds is None
    assert plan.unpriced_fits == 6
    assert plan.default_core_hours is None


def test_a_member_with_no_model_is_counted_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cost, "COSTS", {})
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("lasso", "classification", 500): 6}))
    builder.add("treatment_learner", "per fold", "SuperLearner", count)
    plan = builder.build("realized", widths={"treatment_learner": (5, 5)})
    assert plan.unpriced_fits == 6
    assert plan.default_core_hours is None


@pytest.mark.usefixtures("linear_costs")
def test_absorb_keeps_a_priced_row() -> None:
    inner = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 3600): 1}))
    inner.add("outcome_learner", "per fold", "SuperLearner", count)
    plan = inner.build("realized", widths={"outcome_learner": (1000, 1000)})
    outer = PlanBuilder()
    outer.absorb(plan, lambda scope: f"replicate, {scope}")
    outer.absorb(plan, lambda scope: f"replicate, {scope}")
    combined = outer.build("realized")
    assert combined.default_core_hours is not None
    assert combined.default_core_hours[0] == pytest.approx(2 * 3.6 / 3600)
    assert combined.rows[0].core_seconds is not None
    assert combined.rows[0].core_seconds[0] == pytest.approx(2 * 3.6)


@pytest.mark.usefixtures("linear_costs")
def test_a_fit_beyond_the_calibrated_sizes_is_marked() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 200_000): 1}))
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    row = builder.build("realized", widths={"outcome_learner": (10, 10)}).rows[0]
    assert row.extrapolated


@pytest.mark.usefixtures("linear_costs")
def test_a_default_point_fit_is_priced() -> None:
    from cleverly import ATE, CausalStudy, PointTreatment
    from cleverly.datasets import make_linear_ate

    frame, _ = make_linear_ate(n=400, seed=1)
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    )
    plan = study.planned_fits(ATE(), random_state=0, q_bounds=(-20.0, 20.0))
    assert plan.unpriced_fits == 0
    assert plan.default_core_hours is not None
    point, low, high = plan.default_core_hours
    assert low < point < high


@pytest.mark.usefixtures("linear_costs")
def test_a_default_longitudinal_fit_is_priced() -> None:
    from cleverly.datasets import make_longitudinal
    from cleverly.longitudinal import LTMLE

    frame, _ = make_longitudinal(n=300, seed=2)
    plan = LTMLE({"always": 1, "never": 0}, reference="never", random_state=0)._planned_fits(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        censoring=["C1", "C2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
    )
    assert plan.unpriced_fits == 0
    assert plan.default_core_hours is not None
