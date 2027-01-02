"""The cost forms of the default library's members, their shape and their refusals (X138 A1 rev 6).

The forms are checked against hand values, and a literal in the format ``p03c_fit.py`` emits is
read back through the module's own names.  The refusals are checked with fake models, so these
tests hold whatever the calibrated constants are.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from cleverly._planned_fits import Count, PlanBuilder
from cleverly.learners import _cost
from cleverly.learners._cost import (
    Boosting,
    Delta,
    Forest,
    LassoLinear,
    LassoLogistic,
    MemberCost,
    NotPriced,
    Relative,
    column_class,
    cost_lines,
    fit_seconds,
    warning_text,
)

H = Boosting(f0=1.0, f1=0.001, a=(0.1, 0.2, 0.3, 0.4), b=(1e-5, 2e-5, 3e-5, 4e-5))
SHAPE = (1.0, 2.0, 3.0, 4.0)


# ----------------------------------------------------------------------------- shape


def test_the_dense_cut_is_boostings_max_bins() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier

    assert HistGradientBoostingClassifier().max_bins == _cost.MAX_BINS


@pytest.mark.parametrize(
    ("distinct", "kind"),
    [(1, 0), (2, 0), (3, 1), (32, 1), (33, 2), (255, 2), (256, 3)],
)
def test_four_counts_split_at_32_and_max_bins(distinct: int, kind: int) -> None:
    column = (np.arange(600) % distinct).astype(float)
    assert column_class(column) == kind
    late = np.r_[np.zeros(1024), column * 1000]
    assert column_class(late) == column_class(late[::-1]) == kind


def test_the_prefix_settles_dense_and_otherwise_the_full_column_is_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: list[int] = []
    unique = np.unique

    def spy(values: np.ndarray) -> np.ndarray:
        sizes.append(np.asarray(values).size)
        return unique(values)

    monkeypatch.setattr(np, "unique", spy)
    # 256 distinct values in the first 1,024: dense without reading the rest.
    assert column_class((np.arange(5000) % 256).astype(float)) == 3
    assert sizes == [_cost.PREFIX]
    # Few distinct values in the prefix: the full column decides, here dense.
    sizes.clear()
    late = np.concatenate([np.zeros(_cost.PREFIX), np.arange(300.0)])
    assert column_class(late) == 3
    assert sizes == [_cost.PREFIX, late.size]
    # 255 in the prefix and in the column: mid.
    assert column_class((np.arange(5000) % 255).astype(float)) == 2


def test_a_design_shape_has_four_counts() -> None:
    rows = 400
    design = np.column_stack(
        [
            np.arange(rows) % 2,
            np.arange(rows) % 5,
            np.arange(rows) % 100,
            np.random.default_rng(0).normal(size=rows),
        ]
    )
    assert _cost.design_shape(design) == (1.0, 1.0, 1.0, 1.0)
    assert _cost.add_shapes((1.0, 0.0, 2.0, 0.0), (0.0, 1.0, 0.0, 3.0)) == (1.0, 1.0, 2.0, 3.0)


# ----------------------------------------------------------------------------- forms


def test_boosting_adds_a_term_per_class() -> None:
    # 1 + 1 + 1 (0.1 + 0.01) + 2 (0.2 + 0.02) + 3 (0.3 + 0.03) + 4 (0.4 + 0.04)
    assert H.seconds(1000, SHAPE) == pytest.approx(5.3)
    assert sum(H.components(1000, SHAPE)) == pytest.approx(5.3)


def test_the_lasso_forms() -> None:
    lc = LassoLogistic(f0=1.0, f1=0.0, c=1e-6, ch=2e-6, v0=3.0)
    # p = 10, v = 0.8 x 10,000 x 0.2 / 10 = 160.
    assert lc.v(10_000, (5.0, 5.0, 0.0, 0.0), 0.2) == pytest.approx(160.0)
    assert lc.seconds(10_000, (5.0, 5.0, 0.0, 0.0), 0.2) == pytest.approx(1.0 + 0.1 + 0.2 / 160)
    lr = LassoLinear(f0=1.0, a=1e-5, b=1e-6, g=1e-8, d=1e-4, e=1e-3, kappa_min=2.0)
    # p = 100, kappa = 8.
    assert lr.seconds(1000, (50.0, 0.0, 0.0, 50.0)) == pytest.approx(
        1.0 + 1000 * (1e-5 + 1e-4 + 1e-4) + 1.0 + 15.0 / 7
    )


def test_the_prevalence_multiplier_and_the_thread_terms() -> None:
    model = MemberCost(
        cpu=H,
        h=0.5,
        cpu_delta={2: Delta(g0=0.1, u=(0.01,) * 4, t=(1e-5,) * 4)},
        wall_delta={2: Delta(g0=-1.0, u=(0.0,) * 4, t=(0.0,) * 4)},
        cpu_relative={8: Relative(rho0=0.1, rho=(0.2,) * 4)},
        wall_relative={8: Relative(rho0=-0.5, rho=(-0.5,) * 4)},
    )
    # (4 x 0.1 x 0.9)^0.5 = 0.6
    assert model.one(1000, SHAPE, 0.1) == pytest.approx(5.3 * 0.6)
    assert model.seconds(1000, SHAPE, 2) == pytest.approx((5.3 + 0.3, 4.3))
    # (1 + rho_j) on each H component: 2 x 1.1 + 3.3 x 1.2.
    assert model.seconds(1000, SHAPE, 8) == pytest.approx((6.16, 2.65))
    assert model.thread_counts == (1, 2, 8)

    forest = Forest(f0=8.0, f1=0.0, beta=1.0, a=(0.0,) * 4, r="power", e=(1.0,) * 4)
    floored = MemberCost(cpu=forest, wall_floor={4: (0.5, 0.5)})
    assert floored.seconds(1000, (1.0, 0.0, 0.0, 1.0), 4) == pytest.approx((8.0, 2.0))
    assert floored.seconds(1000, (1.0, 0.0, 0.0, 9.0), 4) == pytest.approx((8.0, 5.5))

    lasso = LassoLogistic(f0=1.0, f1=0.0, c=0.0, ch=0.0, v0=0.0)
    factor = MemberCost(
        cpu=lasso,
        cpu_factor={4: ((1000, 2.0), (10_000, 1.0))},
        wall_factor={4: ((1000, 1.0), (10_000, 0.25))},
    )
    cpu, wall = factor.seconds(math.sqrt(1e7), SHAPE, 4)
    assert (cpu, wall) == pytest.approx((math.sqrt(2.0), 0.5))
    assert factor.seconds(100, SHAPE, 4) == pytest.approx((2.0, 1.0))


def test_a_literal_in_the_emitted_format_reads_back() -> None:
    # The format p03c_fit.member_literal emits, evaluated in this module's names.
    literal = (
        "MemberCost(cpu=Boosting(f0=1.0, f1=0.001, a=(0.1, 0.2, 0.3, 0.4), "
        "b=(1e-05, 2e-05, 3e-05, 4e-05)), h=0.5, "
        "cpu_delta={2: Delta(g0=0.1, u=(0.01, 0.01, 0.01, 0.01), t=(1e-05, 1e-05, 1e-05, 1e-05))}, "
        "wall_delta={2: Delta(g0=0.0, u=(0.0, 0.0, 0.0, 0.0), t=(0.0, 0.0, 0.0, 0.0))})"
    )
    model = eval(literal, vars(_cost).copy())
    assert model.seconds(1000, [1, 2, 3, 4], 1, 0.5)[0] == pytest.approx(5.3)
    assert model.seconds(1000, [1, 2, 3, 4], 2, 0.5) == pytest.approx((5.6, 5.3))
    with pytest.raises(KeyError):
        model.seconds(1000, [1, 2, 3, 4], 4, 0.5)
    for literal in (
        "Forest(f0=0.5, f1=0.0, beta=0.56, a=(0.001, 0.002, 0.003, 0.004), r='log', e=(1.0, 1.0, 1.0, 0.5))",
        "LassoLogistic(f0=0.1, f1=1e-06, c=1e-07, ch=0.0, v0=3.0, ceiling=(1e-09, 1e-07))",
        "LassoLogistic(f0=0.1, f1=1e-06, c=1e-07, ch=0.0, v0=3.0, ceiling=None)",
        "LassoLinear(f0=0.1, a=1e-06, b=1e-07, g=1e-09, d=1e-05, e=0.0, kappa_min=2.0)",
    ):
        form = eval(literal, vars(_cost).copy())
        assert MemberCost(cpu=form).seconds(5000, [1, 2, 3, 4], 1, 0.3)[0] > 0.0


# ----------------------------------------------------------------------------- refusals


def _costs(monkeypatch: pytest.MonkeyPatch, **models: MemberCost) -> None:
    monkeypatch.setattr(
        _cost,
        "COSTS",
        {tuple(key.split("__")): model for key, model in models.items()},
    )


def test_a_lasso_classifier_below_v0_is_not_priced_up_to_its_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    form = LassoLogistic(f0=0.0, f1=0.0, c=1e-6, ch=0.0, v0=3.0, ceiling=(1e-9, 1e-7))
    _costs(monkeypatch, lasso__classification=MemberCost(cpu=form))
    shape = (100.0, 0.0, 0.0, 0.0)
    # v = 0.8 x 1,000 x 0.1 / 100 = 0.8 < 3
    refused = fit_seconds("lasso", "classification", 1000, shape, prevalence=0.1)
    assert isinstance(refused, NotPriced)
    assert refused.ceiling == pytest.approx((66_000 * 1e-9 + 1e-7) * 1000 * 100)
    assert "fewer than 3 training events" in refused.reason
    # v = 0.8 x 1,000 x 0.5 / 100 = 4 >= 3
    assert not isinstance(fit_seconds("lasso", "classification", 1000, shape), NotPriced)

    plan = _plan("lasso", "classification", 1000, 0.1, shape)
    (note,) = [n for n in cost_lines(plan, None)[2] if "not priced" in n]
    assert note.startswith("Lasso (classification) is not priced on 6 candidate fits: ")
    assert note.endswith(
        f"; the solver can take up to {_cost._figure(6 * refused.ceiling / 3600)} on them."
    )

    # When the grid check on the ceiling failed, no bound is stated.
    bare = LassoLogistic(f0=0.0, f1=0.0, c=1e-6, ch=0.0, v0=3.0, ceiling=None)
    _costs(monkeypatch, lasso__classification=MemberCost(cpu=bare))
    plan = _plan("lasso", "classification", 1000, 0.1, shape)
    (note,) = [n for n in cost_lines(plan, None)[2] if "not priced" in n]
    assert "up to" not in note and note.endswith(_cost.BELOW_V0 + ".")
    assert plan.unpriced_members[0].ceiling is None


def test_a_lasso_regression_below_its_kappa_is_refused_by_rows_per_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    form = LassoLinear(f0=0.0, a=1e-6, b=0.0, g=0.0, d=0.0, e=1e-3, kappa_min=2.0)
    _costs(monkeypatch, lasso__regression=MemberCost(cpu=form))
    # kappa = 0.8 x 100 / 50 = 1.6 < 2: fewer than 2.5 rows per column.
    refused = fit_seconds("lasso", "regression", 100, (50.0, 0.0, 0.0, 0.0))
    assert isinstance(refused, NotPriced) and refused.ceiling is None
    assert not isinstance(fit_seconds("lasso", "regression", 125, (50.0, 0.0, 0.0, 0.0)), NotPriced)


def test_a_fit_above_the_calibrated_rows_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _costs(monkeypatch, random_forest__regression=MemberCost(cpu=H))
    assert not isinstance(fit_seconds("random_forest", "regression", 90_000, SHAPE), NotPriced)
    refused = fit_seconds("random_forest", "regression", 90_001, SHAPE)
    assert isinstance(refused, NotPriced) and "90,000 rows" in refused.reason


def test_a_pair_without_a_model_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    _costs(monkeypatch)
    monkeypatch.setattr(_cost, "UNPRICED", {("lasso", "regression"): "it missed the gate"})
    assert fit_seconds("lasso", "regression", 1000, SHAPE) == NotPriced("it missed the gate")
    assert fit_seconds("lasso", "classification", 1000, SHAPE) == NotPriced(_cost.NO_MODEL)


def test_unpriced_boosting_suppresses_the_total(monkeypatch: pytest.MonkeyPatch) -> None:
    _costs(monkeypatch, random_forest__regression=MemberCost(cpu=H))
    builder = PlanBuilder()
    sizes = Counter(
        {
            ("random_forest", "regression", 1000, 0.5, False): 2,
            ("hist_gradient_boosting", "regression", 1000, 0.5, False): 3,
        }
    )
    builder.add("outcome_learner", "per fold", "SuperLearner", Count(fits=1, sizes=sizes))
    plan = builder.build("realized", shape=(SHAPE, SHAPE))
    assert plan.total_suppressed
    assert plan.default_core_hours is not None  # the forest's share alone
    cpu, wall, notes = cost_lines(plan, 4)
    assert cpu.startswith("not stated") and wall is None
    assert notes[0].startswith("No total is stated") and "alone" in notes[0]
    assert any(
        n.startswith("Histogram gradient boosting (regression) is not priced") for n in notes
    )
    text = warning_text(plan, 4, 0.1)
    assert text.startswith("No total is stated") and "estimated at" in text
    assert "planned candidate fits are estimated" not in text


def _plan(member: str, task: str, rows: int, prevalence: float, shape: _cost.Shape) -> object:
    builder = PlanBuilder()
    count = Count(fits=1, sizes=Counter({(member, task, rows, prevalence, False): 6}))
    builder.add("treatment_learner", "per fold", "SuperLearner", count)
    return builder.build("realized", shape=(shape, shape))


@pytest.mark.parametrize(
    ("task", "rows", "shape", "one", "cpu", "wall"),
    [
        ("classification", 1000, (4, 5, 6, 7), 0.380603763, 0.69240436472, 0.41678726000009353),
        ("regression", 20000, (1, 2, 3, 24), 2.628275933, 3.39585785005, 2.759518709002549),
    ],
)
def test_calibrated_boosting(task, rows, shape, one, cpu, wall) -> None:
    member = "hist_gradient_boosting"
    assert fit_seconds(member, task, rows, shape) == pytest.approx((one, one, False), rel=1e-12)
    assert fit_seconds(member, task, rows, shape, threads=2) == pytest.approx(
        (cpu, wall, False), rel=1e-12
    )
    assert fit_seconds(member, task, rows, shape, threads=4) == pytest.approx(
        (cpu, wall, True), rel=1e-12
    )


def test_calibrated_lasso() -> None:
    def price(rows: int, threads: int = 1):
        return fit_seconds("lasso", "classification", rows, SHAPE, prevalence=0.05, threads=threads)

    # 0.8 * 1000 * 0.05 / 10 is exactly four events per column.
    assert price(1000) == pytest.approx((0.096326946, 0.096326946, False), rel=1e-12)
    assert price(1000, 4) == pytest.approx((0.096326946, 0.096326946, True), rel=1e-12)
    refused = price(999)
    assert isinstance(refused, NotPriced)
    assert _cost.BELOW_V0 in refused.reason and refused.ceiling is None


@pytest.mark.parametrize(
    ("member", "task"),
    [("random_forest", "classification"), ("random_forest", "regression"), ("lasso", "regression")],
)
def test_calibration_miss(member: str, task: str) -> None:
    refused = fit_seconds(member, task, 1000, SHAPE)
    assert isinstance(refused, NotPriced)
    assert "1.5" in refused.reason


def test_forest_rates_and_rare_dense_interaction() -> None:
    form = Forest(0.5, 1e-5, 0.5, (1.0, 2.0, 3.0, 4.0), "log", (0.0, 0.5, 1.0, 1.5), u=0.6)
    model = MemberCost(cpu=form, h=0.4)
    for pi in (0.0, 0.02, 0.15, 0.5, 1.0):
        q = max(0.0784, 4 * pi * (1 - pi))
        dense = 4 * 4 * 8 * (1 - 0.6 * math.sqrt(4 / 106) * math.log(q))
        expected = q**0.4 * (0.5 + 0.0016 + 160 * (1 + 8 + 36 + dense) / math.sqrt(10))
        assert model.one(160, SHAPE, pi) == pytest.approx(expected)


def test_edge_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    form = LassoLinear(0, 0, 0, 0, 0, 1, 1.25)
    model = MemberCost(cpu=form, cpu_offset={4: 5.0}, wall_offset={4: 2.0})
    _costs(monkeypatch, lasso__regression=model)
    shape = (100.5, 0.0, 0.0, 219.5)
    for n in (500, 501):
        one = 320 * 420.5 / (0.8 * n / 320 - 1)
        for k in (1, 2, 3, 4, 8):
            t = math.log(min(k, 4), 4)
            assert model.price(n, shape, k)[0] == pytest.approx(one ** (1 - t) * (one + 5) ** t)
    for n, counts in [(499, shape), (0, shape), (10, (0.0, 0.0, 0.0, 0.0))]:
        assert isinstance(fit_seconds("lasso", "regression", n, counts, screened=True), NotPriced)
