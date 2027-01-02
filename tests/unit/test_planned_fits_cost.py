"""The priced count of the default learner library's fits (X138 part A).

``planned_fits`` records each default-library candidate fit by its training rows, target
prevalence and screening, and :meth:`PlanBuilder.build` prices them at the role's design
shapes on each member's threads with
:mod:`cleverly.learners._cost`.  These tests pin the bookkeeping with a fake cost model, so they
hold whatever the calibrated constants are.
"""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly._planned_fits import Count, PlanBuilder, count_learner
from cleverly.learners import SuperLearner, _cost
from cleverly.learners._cost import SPREAD, Boosting, MemberCost


@pytest.fixture
def linear_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every member and task costs ``rows * width / 1e6`` seconds."""
    model = MemberCost(cpu=Boosting(f0=0.0, f1=0.0, a=(0.0,) * 4, b=(1e-6,) * 4))
    costs = {(m, t): model for m in _cost.DEFAULT_MEMBERS for t in ("classification", "regression")}
    monkeypatch.setattr(_cost, "COSTS", costs)


def _binary(n: int) -> np.ndarray:
    return (np.arange(n) % 2).astype(float)


def test_a_default_ensemble_records_each_members_fits_by_rows() -> None:
    count = count_learner(SuperLearner(task="classification", n_folds=5), _binary(1000))
    for member in _cost.DEFAULT_MEMBERS:
        assert count.sizes[(member, "classification", 800, 0.5, False)] == 5
        assert count.sizes[(member, "classification", 1000, 0.5, False)] == 1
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
    one = Count(fits=1, sizes=Counter({("random_forest", "regression", 100, 0.5, False): 2}))
    total = Count()
    total.add(one, times=3)
    total.add(one)
    assert total.sizes == Counter({("random_forest", "regression", 100, 0.5, False): 8})
    assert one.scaled(5).sizes[("random_forest", "regression", 100, 0.5, False)] == 10


@pytest.mark.usefixtures("linear_costs")
def test_build_prices_rows_at_the_role_shape_range() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 1000, 0.5, False): 2}))
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    shapes = {"outcome_learner": ((4.0, 2.0, 1.0, 3.0), (10.0, 10.0, 5.0, 5.0))}
    row = builder.build("realized", shapes).rows[0]
    assert row.core_seconds == pytest.approx(
        (2 * 1000 * 20 / 1e6, 2 * 1000 * 10 / 1e6 / SPREAD, 2 * 1000 * 30 / 1e6 * SPREAD)
    )
    assert row.unpriced_fits == 0


@pytest.mark.usefixtures("linear_costs")
def test_a_role_with_no_width_is_counted_unpriced() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("lasso", "classification", 500, 0.5, False): 6}))
    builder.add("treatment_learner", "per fold", "SuperLearner", count)
    plan = builder.build("realized", {})
    assert plan.rows[0].core_seconds is None
    assert plan.unpriced_fits == 6
    assert plan.default_core_hours is None


def test_a_member_with_no_model_is_counted_unpriced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cost, "COSTS", {})
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("lasso", "classification", 500, 0.5, False): 6}))
    builder.add("treatment_learner", "per fold", "SuperLearner", count)
    plan = builder.build("realized", shape=((5.0, 0.0, 0.0, 0.0), (5.0, 0.0, 0.0, 0.0)))
    assert plan.unpriced_fits == 6
    assert plan.default_core_hours is None
    (item,) = plan.unpriced_members
    assert (item.member, item.task, item.fits, item.ceiling) == ("lasso", "classification", 6, None)
    assert item.reason == _cost.NO_MODEL


@pytest.mark.usefixtures("linear_costs")
def test_absorb_keeps_a_priced_row() -> None:
    inner = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 3600, 0.5, False): 1}))
    inner.add("outcome_learner", "per fold", "SuperLearner", count)
    plan = inner.build("realized", shape=((0.0, 0.0, 0.0, 1000.0), (0.0, 0.0, 0.0, 1000.0)))
    outer = PlanBuilder()
    outer.absorb(plan, lambda scope: f"replicate, {scope}")
    outer.absorb(plan, lambda scope: f"replicate, {scope}")
    combined = outer.build("realized")
    assert combined.default_core_hours is not None
    assert combined.default_core_hours[0] == pytest.approx(2 * 3.6 / 3600)
    assert combined.rows[0].core_seconds is not None
    assert combined.rows[0].core_seconds[0] == pytest.approx(2 * 3.6)


@pytest.mark.usefixtures("linear_costs")
def test_a_fit_below_the_calibrated_rows_is_marked() -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("random_forest", "regression", 200, 0.5, False): 1}))
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    row = builder.build("realized", shape=((0.0, 0.0, 0.0, 10.0), (0.0, 0.0, 0.0, 10.0))).rows[0]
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


# ----------------------------------------------------------------- shapes, threads, screens


def test_columns_are_classed_by_distinct_values() -> None:
    from cleverly.learners._cost import column_class, design_shape

    rng = np.random.default_rng(0)
    binary = _binary(500)
    coded = (np.arange(500) % 7).astype(float)
    mid = (np.arange(500) % 200).astype(float)
    dense = rng.normal(size=500)
    assert [column_class(c) for c in (binary, coded, mid, dense)] == [0, 1, 2, 3]
    assert design_shape(np.column_stack([binary, coded, mid, dense, binary])) == (
        2.0,
        1.0,
        1.0,
        1.0,
    )


def test_point_shapes_read_the_treatment_and_outcome_designs() -> None:
    from cleverly._planned_fits import point_shapes

    rng = np.random.default_rng(1)
    covariates = np.column_stack([_binary(400), rng.normal(size=400)])
    data = SimpleNamespace(
        covariates=covariates,
        covariate_names=("W1", "W2"),
        mechanism_covariates=covariates[:, :1],
        mechanism_covariate_names=("W1",),
        treatment=_binary(400),
    )
    narrow, wide = point_shapes(data)
    assert narrow == (1.0, 0.0, 0.0, 0.0)
    assert wide == (2.0, 0.0, 0.0, 1.0)  # both covariates and the binary treatment


def test_a_width_without_classes_prices_dense_and_says_so(
    linear_costs: None,
) -> None:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({("lasso", "regression", 1000, 0.5, False): 1}))
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    plan = builder.build("realized", width=(10, 30))
    assert plan.shape_unknown
    assert plan.rows[0].core_seconds == pytest.approx(
        (1000 * 20 / 1e6, 1000 * 10 / 1e6 / SPREAD, 1000 * 30 / 1e6 * SPREAD)
    )


def test_threads_beyond_the_measured_counts_scale_cpu_and_hold_wall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = Boosting(f0=1.0, f1=0.0, a=(0.0,) * 4, b=(0.0,) * 4)  # 1 second on one thread
    model = MemberCost(cpu=one, cpu_offset={4: 1.0}, wall_offset={4: -0.5})
    assert model.price(1000, (1.0, 0.0, 0.0, 0.0), threads=4) == pytest.approx((2.0, 0.5, False))
    cpu, wall, beyond = model.price(1000, (1.0, 0.0, 0.0, 0.0), threads=8)
    assert (cpu, wall, beyond) == pytest.approx((2.0, 0.5, True))
    # Between modelled counts the log seconds interpolate in log threads.
    cpu, wall, beyond = model.price(1000, (1.0, 0.0, 0.0, 0.0), threads=2)
    assert cpu == pytest.approx(np.sqrt(2.0)) and wall == pytest.approx(np.sqrt(0.5))
    assert not beyond
    # The literal's own method prices only the modelled counts, as p03c's reference does.
    with pytest.raises(KeyError):
        model.seconds(1000, (1.0, 0.0, 0.0, 0.0), threads=2)
    monkeypatch.setattr(_cost, "COSTS", {("hist_gradient_boosting", "regression"): model})
    builder = PlanBuilder()
    count = Count(
        fits=1, sizes=Counter({("hist_gradient_boosting", "regression", 1000, 0.5, False): 1})
    )
    builder.add("outcome_learner", "per fold", "SuperLearner", count)
    plan = builder.build(
        "realized",
        shape=((1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        threads={"hist_gradient_boosting": 8},
    )
    assert plan.beyond_threads
    assert dict(plan.threads) == {"hist_gradient_boosting": 8}


def test_a_screened_forest_is_priced_at_its_costliest_corner() -> None:
    # With beta < 1 the width penalty falls as binary columns join: the corner without them
    # costs more than the full design.
    forest = _cost.Forest(
        f0=0.0, f1=0.0, beta=0.5, a=(1e-6, 1e-6, 1e-3, 1e-3), r="power", e=(1.0,) * 4
    )
    model = MemberCost(cpu=forest)
    full = model.price(1000, (4.0, 0.0, 1.0, 1.0))[0]
    corner = model.price(1000, (0.0, 0.0, 1.0, 1.0))[0]
    assert corner > full
    assert model.screened(1000, (4.0, 0.0, 1.0, 1.0))[0] == pytest.approx(corner)
    # At beta = 1 the forest grows in every count, so the full design is the maximum.
    flat = MemberCost(
        cpu=_cost.Forest(0.0, 0.0, 1.0, (1e-6, 1e-6, 1e-3, 1e-3), "power", (1.0,) * 4)
    )
    assert flat.screened(1000, (4.0, 0.0, 1.0, 1.0)) == flat.price(1000, (4.0, 0.0, 1.0, 1.0))


def test_a_screened_treatment_is_recorded_as_screened() -> None:
    count = count_learner(
        SuperLearner(task="classification", n_folds=2), _binary(1000), screened=True
    )
    assert count.sizes
    assert all(key[4] for key in count.sizes)
    assert all(key[3] == 0.5 for key in count.sizes)


def test_the_prevalence_of_a_binary_target_is_recorded() -> None:
    target = (np.arange(1000) % 10 == 0).astype(float)
    count = count_learner(SuperLearner(task="classification", n_folds=2), target)
    assert {key[3] for key in count.sizes} == {0.1}


def test_a_rare_prevalence_keeps_four_decimals() -> None:
    target = (np.arange(10_000) % 400 == 0).astype(float)
    count = count_learner(SuperLearner(task="classification", n_folds=2), target)
    assert {key[3] for key in count.sizes} == {0.0025}


def test_separate_mid_and_dense_corners() -> None:
    from itertools import product

    model = MemberCost(
        cpu=_cost.Forest(0.0, 0.0, 0.5, (0.01, 0.02, 0.005, 0.2), "log", (1.0, 1.0, 1.0, 1.0))
    )
    assert model.screened(20, (0.0, 0.0, 99.0, 1.0))[0] == pytest.approx(4)
    for shape in product(range(3), repeat=4):
        if sum(shape):
            want = max(model.one(20, x) for x in product(*(range(v + 1) for v in shape)) if sum(x))
            assert model.screened(20, shape)[0] == pytest.approx(want)
