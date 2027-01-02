"""Nonzero witnesses for bounded policy differences and their hidden variance."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.inference import implied_correlation, interval_reference, skew_widened_ci
from cleverly.inference._hidden import (
    Node,
    PolicyRecord,
    Population,
    _cuts,
    _reach,
    hidden_variance,
)
from cleverly.inference.influence import LeverageCorrection, with_leverage
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.inference.node_variance import NodeLoadings, NodeVariance
from cleverly.inference.policy import PolicyCovariance, PolicyVariance
from cleverly.inference.results import estimate_covariance
from cleverly.interventions import Incremental
from tests.unit.test_asymmetric_default import _arms, _mover_of

Z = norm.isf(0.025)


def _tilt(odds, rare=False):
    n = 4000 if rare else 1000
    rng = np.random.default_rng(15)
    a = np.repeat([0, 1], n // 2)
    y = np.repeat(
        rng.binomial(1, np.where(a[::2], 0.045, 0.0045) if rare else 0.3 + 0.1 * a[::2]), 2
    )
    frame = pd.DataFrame({"A": a, "Y": y, "W": np.tile([-1.0, 1.0], n // 2), "g0": 0.5, "g1": 0.5})
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(C=1e12, tol=1e-13),
            cross_fit=False,
            random_state=0,
            simultaneous=False,
            incremental=[Incremental(1.0), Incremental(odds)],
            estimands=None,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            treatment_probabilities={0: "g0", 1: "g1"},
        )
        .single()
    )
    return next(v for k, v in fit.estimates.items() if k.startswith("ate")), a, y


def test_scale_identity():
    e, a, y = _tilt(1.05)
    means = np.array([y[a == j].mean() for j in (0, 1)])
    curve = 2 * (2 * a - 1) * (y - means[a])
    from cleverly.inference import make_estimate

    ate = make_estimate("ate", means[1] - means[0], curve, n=len(y), rule_widened=False)
    expected = skew_widened_ci(
        ate.psi, ate.std_error, 0.05, df=max(5, ate.small_sample_df), acceleration=ate.acceleration
    )
    factor = 1.05 / 2.05 - 0.5
    assert e.ci == pytest.approx(np.asarray(expected) * factor, abs=1e-12)
    assert np.ptp(_mover_of(e)) > 1.05 * np.ptp(e.ci)


def test_both_faults():
    e, _, _ = _tilt(2.0, True)
    assert min(e.psi - e.ci[0], e.ci[1] - e.psi) >= Z * e.std_error
    e, _, _ = _tilt(1.05)
    assert np.ptp(e.ci) < 1.05 * 2 * Z * e.std_error


def _record(a, y, p, *, q=None, g=None, w=None, rows=None, residual=None, raw=None):
    n = len(y)
    probs = np.column_stack((1 - np.broadcast_to(p, n), np.broadcast_to(p, n)))
    if g is None:
        g = np.full(n, 0.5)
    g = np.column_stack((1 - g, g))
    node = Node(a, g, g if raw is None else raw, np.ones(n, bool))
    pop = Population(
        np.arange(n) if rows is None else rows,
        np.ones(n) if w is None else w,
        y,
        (1, None),
        (node,),
    )
    prediction = np.full_like(g, 0.5) if q is None else np.column_stack((q, q))
    return PolicyRecord(
        pop, (probs,), (prediction,), (np.zeros(n) if residual is None else residual,)
    )


def _pair(seed=1, shared=True):
    one, zero, e = _arms(seed, n=100)
    a = np.arange(100) % 2
    y = np.zeros(100)
    r = _record(a, y, 1.0)
    s = _record(a, y, 0.5 if shared else 0.0)
    return replace(e, components=(replace(one, _record=r), replace(zero, _record=s)))


def test_indexed_rows():
    e = _pair()
    one, zero = e.components
    r = one._record
    s = zero._record
    idx = np.flatnonzero(np.arange(100) % 2)[:5]
    small = _record(np.ones(5, int), np.zeros(5), 1.0, rows=idx)
    assert r.shared(small)
    assert not small.shared(replace(small, population=replace(small.population, rows=idx + 20)))
    assert replace(e, components=(one, replace(zero, _record=small))).interval_scale == "skew_t"
    assert implied_correlation(e.variance, one.variance, zero.variance) < 0.3
    assert e.interval_scale == "skew_t"
    assert _pair(shared=False).interval_scale == "mover"
    assert s.shared(r)


def test_options():
    e = _pair()
    corrected = with_leverage(e, LeverageCorrection(20.0, 20.0, 1.0))
    assert corrected.std_error**2 == pytest.approx(
        e.variance * corrected.leverage.multiplier + e._added
    )
    assert corrected.ci == pytest.approx(
        skew_widened_ci(
            e.psi, corrected.std_error, 0.05, df=corrected.effective_df, acceleration=e.acceleration
        )
    )
    for item in (replace(e, n_clusters=10), replace(e, reference_df=8.0)):
        assert item._added == 0 and item.interval_scale == "identity"
    policy = PolicyVariance(PolicyCovariance(("a",), np.ones((1, 1))), np.ones(1), e.variance, 1.0)
    union = replace(e, policy=policy, variance=1.0)
    assert union.ci == pytest.approx((e.psi - Z, e.psi + Z))
    end = interval_reference(e, margin=0.02)
    assert (end.lower, end.upper) == pytest.approx((e.ci[0] - 0.02, e.ci[1] + 0.02))


def test_endpoints():
    e = _pair()
    for s in (0.02, 0.06):
        end = interval_reference(e, psi=0.1, std_error=s, influence_curve=-e.influence_curve)
        expected = skew_widened_ci(
            0.1, np.sqrt(s * s + e._added), 0.05, df=e.effective_df, acceleration=-e.acceleration
        )
        assert (end.lower, end.upper) == pytest.approx(expected)
    e = _pair(shared=False)
    a, b = e.components

    def spread(r):
        return np.sqrt(a.variance + b.variance - 2 * r * np.sqrt(a.variance * b.variance))

    e = replace(e, variance=spread(0.28) ** 2)
    end = interval_reference(e, std_error=spread(0.32), components=e.components)
    assert end.interval_scale == "skew_t"


def test_inversion():
    e = _pair()
    previous = (-np.inf, np.inf)
    for alpha in (0.01, 0.05, 0.1, 0.2):
        read = interval_reference(e, level=1 - alpha)
        lo, hi = read.lower, read.upper
        assert previous[0] <= lo < hi <= previous[1]
        previous = lo, hi
        for null in (lo - 0.001, lo + 0.001, hi - 0.001, hi + 0.001):
            assert (e.wald_test(null=null).pvalue < alpha) == (null < lo or null > hi)


def test_sign():
    e = _pair()
    if e.acceleration < 0:
        e = replace(
            e, components=e.components[::-1], psi=-e.psi, influence_curve=-e.influence_curve
        )
    reverse = replace(
        e, components=e.components[::-1], psi=-e.psi, influence_curve=-e.influence_curve
    )
    assert reverse.ci == pytest.approx(-np.array(e.ci[::-1]))
    assert e.ci[1] - e.psi > t.isf(0.025, e.effective_df) * e.std_error


def test_choice():
    e = _pair(shared=False)
    a, b = e.components
    # Unequal arm variances and an exactly representable covariance numerator.
    for r in (0.29, 0.3, np.nextafter(0.3, 1.0), 0.31):
        scale = 10.0 if r == 0.3 else 1.0
        first, second = scale, scale * 4
        if r == np.nextafter(0.3, 1.0):
            second = first
        variance = first + second - 2 * r * np.sqrt(first * second)
        actual = implied_correlation(variance, first, second)
        if r in (0.3, np.nextafter(0.3, 1.0)):
            assert actual == r
        assert (actual <= 0.3) == (r <= 0.3)
        item = replace(
            e,
            variance=variance,
            components=(replace(a, variance=first), replace(b, variance=second)),
        )
        assert item.interval_scale == ("mover" if r <= 0.3 else "skew_t")
    assert e._added == 0


def test_no_gap():
    e = _pair()
    a, b = e.components
    for n in (10, 100):
        same = replace(e, n_clusters=n, components=(a, replace(b, _record=a._record)))
        assert same.support.label == "experimental" and "No row" in same.support.reason
        if n == 100:
            assert same.interval_scale == "mover"
    one = replace(e, variance=0.0, influence_curve=np.zeros(100))
    assert one.interval_scale == "skew_t" and one.effective_df == 99 and one.acceleration == 0.0
    assert one.std_error > 0
    tilt, _, _ = _tilt(1.0 + 1e-13)
    assert tilt.interval_scale == "mover" and "No row" in tilt.support.reason


@pytest.mark.parametrize("size,risk", [(1, 0.0), (40, 0.0), (40, 1e-14)])
def test_a_small_event_free_subset(size, risk):
    e = _pair()
    a, b = e.components
    idx = np.arange(100)
    zero = _record(idx % 2, np.zeros(100), (idx >= size).astype(float), q=np.full(100, risk))
    one = _record(idx % 2, np.zeros(100), 1.0, q=np.full(100, risk))
    item = replace(
        e,
        variance=risk**2,
        influence_curve=e.influence_curve * risk,
        components=(replace(a, _record=one), replace(b, _record=zero)),
    )
    assert item.interval_scale == "skew_t" and item._added > 0


def test_one_shared_row_at_low_correlation():
    e = _pair()
    a, b = e.components
    idx = np.arange(100)
    zero = _record(idx % 2, np.zeros(100), (idx == 1).astype(float))
    item = replace(
        e,
        variance=18.0,
        components=(replace(a, variance=10.0), replace(b, variance=10.0, _record=zero)),
    )
    assert implied_correlation(item.variance, 10.0, 10.0) == 0.1
    assert item.interval_scale == "skew_t"


def test_live_components():
    e = _pair()
    assert e._added > 0
    plain = replace(e, components=None)
    assert plain.interval_scale == "identity" and plain._added == 0
    moved = replace(e, components=_pair(shared=False).components)
    assert moved.interval_scale == "mover" and moved._added == 0


@pytest.mark.parametrize("m", range(7))
@pytest.mark.parametrize("value", [0.0, 0.3, 1.0])
def test_constant(m, value):
    n = 12
    a = (np.arange(n) < m).astype(int)
    y = np.full(n, value)
    w = np.arange(1, n + 1, dtype=float)
    one, zero = (_record(a, y, p, w=w) for p in (1.0, 0.0))

    def q(count):
        return 1 - 0.05 ** (1 / count) if count else 1.0

    # The weights order the cuts, so check all prefixes by hand.
    expected = (
        sum(
            max(
                q(np.sum(a[j:] == level))
                * w[j:].sum()
                / w.sum()
                * (max(value, 1 - value) if np.any(a[j:] == level) else 1.0)
                for j in range(n)
            )
            ** 2
            for level in (0, 1)
        )
        / norm.isf(0.05) ** 2
    )
    assert hidden_variance(one, zero, 0.1) == pytest.approx(expected)


def test_cuts():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    m = np.ones(4)
    q = 1 - 0.025**0.5
    assert _reach(np.array([9.0, 9.0, 1.0, 1.0]) * 1e-9, m, y, 0.05) == pytest.approx(2 * q)
    assert _reach(m, m, np.array([0.2, 0.3, 0.2, 0.3]), 0.05) == 0
    for outcome, pred in ((y, y), (1 - y, 1 - y)):
        assert _cuts(m, m, outcome, pred, 0.05) == pytest.approx(2 * q)
    assert _reach(m, m, np.full(4, np.nan), 0.05) == 4


def test_both_orders():
    a = np.zeros(1100, int)
    a[:24] = 1
    a[-2:] = 1
    y = np.zeros(1100)
    y[-1] = 1
    mass = np.repeat([1.0, 0.2], [600, 500])
    raw = np.repeat([0.04, 0.004], [600, 500])
    followers = np.where(a, y, np.nan)
    expected = (1 - 0.025 ** (1 / 24)) * 600 / 6000
    assert expected == pytest.approx(0.01424736)
    for g in (raw, np.full(1100, 0.05)):
        free = np.column_stack((1 - raw, raw))
        one, zero = (_record(a, y, p, g=g, raw=free) for p in (mass, 0.0))
        reaches = [_reach(mass / x, mass, followers, 0.05) for x in (raw, g)]
        assert hidden_variance(one, zero, 0.05) == pytest.approx(
            (max(reaches) / 1100 / Z) ** 2
            + (_reach(mass / (1 - g), mass, np.where(a, np.nan, y), 0.05) / 1100 / Z) ** 2,
            abs=1e-8,
        )
    assert max(reaches) / 6000 == pytest.approx(expected)


def _paths(p):
    a, b = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], 100, axis=0).T
    y = np.zeros(400)
    y[300:350] = 1
    one = _record(a, y, p[0])
    two = _record(b, y, p[1])
    pop = replace(one.population, nodes=one.population.nodes + two.population.nodes)
    return PolicyRecord(
        pop,
        one.chances + two.chances,
        (np.tile([0.0, 0.5 * p[1]], (400, 1)), np.column_stack((np.zeros(400), 0.5 * a))),
        (np.zeros(400), y - 0.5 * a * b),
    )


def test_cancellation():
    one, zero = _paths((0.8, 0.2)), _paths((0.4, 0.4))
    assert hidden_variance(one, zero, 0.05) == pytest.approx(0.00008179, abs=5e-9)
    assert one.shared(zero)
    assert (
        hidden_variance(
            one, replace(zero, population=replace(zero.population, target=(2, None))), 0.05
        )
        == 0
    )


def test_bands():
    items = {str(i): _pair(i, shared=i != 3) for i in range(4)}
    plain = {k: replace(e, components=None) for k, e in items.items()}
    a, b = (simultaneous_bands(x, random_state=4, band_scale="identity") for x in (items, plain))
    assert a.critical_value == b.critical_value
    assert a.bands["3"] == b.bands["3"]
    for k, e in items.items():
        assert a.bands[k] == pytest.approx(
            e.psi + np.array([-1, 1]) * a.critical_value * e.std_error
        )
    assert np.diag(estimate_covariance(items, None)) == pytest.approx(
        [e.std_error**2 for e in items.values()]
    )


def test_supplements():
    e = _pair()
    for size in (0.5, 2.0):
        part = size * e._added
        weights = np.full((100, 1, 1), np.sqrt(100 * part))
        node = NodeVariance(
            NodeLoadings(("a",), weights, (1,), False, 100, (), decision=weights / 2),
            np.ones(1),
            e.variance,
        )
        item = replace(e, node=node, variance=e.variance + part)
        assert item.std_error**2 == pytest.approx(e.variance + max(part, e._added))


def test_first_regression_residual():
    one, zero = (_paths(p) for p in ((0.8, 0.2), (0.4, 0.4)))

    def shifted(record):
        return replace(record, residuals=(np.full(400, 0.03), record.residuals[1]))

    assert hidden_variance(shifted(one), shifted(zero), 0.05) == pytest.approx(7.92533812585989e-5)


def test_before_bound():
    a = np.zeros(1100, int)
    a[:24] = 1
    a[600:602] = 1
    y = np.zeros(1100)
    y[601] = y[602] = 1
    raw = np.repeat([0.004, 0.04], [600, 500])
    free = np.column_stack((1 - raw, raw))
    one, zero = (_record(a, y, p, g=np.full(1100, 0.05), raw=free) for p in (1.0, 0.0))
    assert hidden_variance(one, zero, 0.05) == pytest.approx((0.07771287148501399 / Z) ** 2)


@pytest.mark.parametrize("reverse", [False, True])
def test_prediction_direction(reverse):
    a = np.tile([0, 1], 20)
    y = np.repeat([0.0, 1.0], 20)
    y[0] = 1.0
    q = np.repeat([0.1, 0.9], 20)
    y[-1] = 0.0
    if reverse:
        y, q = 1 - y, 1 - q
    one, zero = (_record(a, y, p, q=q) for p in (1.0, 0.0))
    assert hidden_variance(one, zero, 0.05) == pytest.approx(2 * ((1 - 0.025**0.1) * 0.5 / Z) ** 2)


def test_last_prediction_and_stopped():
    a = np.tile([0, 1], 20)
    y = np.repeat([0.0, 1.0], 20)
    last = _record(a, y, 0.5, q=y)

    def plan(p):
        first = _record(a, y, p)
        return PolicyRecord(
            replace(first.population, nodes=first.population.nodes + last.population.nodes),
            first.chances + last.chances,
            first.predictions + last.predictions,
            first.residuals + last.residuals,
        )

    one, zero = plan(1.0), plan(0.0)
    expected = 2 * ((1 - 0.025**0.1) * 0.5 / Z) ** 2
    assert hidden_variance(one, zero, 0.05) == pytest.approx(expected)

    def stopped(record):
        first, second = record.population.nodes
        pop = replace(record.population, nodes=(first, replace(second, active=y == 0)))
        return replace(record, population=pop)

    assert hidden_variance(stopped(one), stopped(zero), 0.05) == pytest.approx(expected)


def test_three_levels_missing():
    a = np.tile([0, 1, 2], 20)
    y = np.zeros(60)
    y[0] = np.nan
    g = np.full((60, 3), 1 / 3)
    pop = Population(np.arange(60), np.ones(60), y, (1, None), (Node(a, g, g, np.ones(60, bool)),))

    def policy(p):
        return PolicyRecord(pop, (np.tile(p, (60, 1)),), (g,), (np.zeros(60),))

    result = hidden_variance(policy([0.4, 0.3, 0.3]), policy([0.1, 0.4, 0.5]), 0.05)
    assert result == pytest.approx(
        (0.09 * (1 - 0.025 ** (1 / 19)) ** 2 + 0.05 * (1 - 0.025 ** (1 / 20)) ** 2) / Z**2
    )


def test_five_percent_stratum_and_separate_strata():
    rng = np.random.default_rng(334)
    n = 4000
    frame = pd.DataFrame(
        {
            "A": rng.binomial(1, 0.5, n),
            "W": rng.normal(size=n),
            "S": np.arange(n) % 20 == 0,
            "Y": rng.binomial(1, 0.4, n),
        }
    )
    frame["S"] = frame.S.astype(int)
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            estimands=("ey", "ate"),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W", "S"], strata="S")
        .single()
    )

    def difference(first, second):
        return fit.contrast(lambda p: p[0] - p[1], [first, second])

    import inspect
    import pickle

    arm = fit["ey[1][S=1]"]
    assert "_record" not in inspect.signature(type(arm)).parameters
    assert replace(arm)._record is arm._record
    restored = pickle.loads(pickle.dumps(arm))
    np.testing.assert_array_equal(restored._record.population.rows, np.flatnonzero(frame.S))
    np.testing.assert_array_equal(restored._record.chances[0], arm._record.chances[0])
    mixed = difference("ey[1]", "ey[1][S=1]")
    assert mixed.components is not None
    assert implied_correlation(mixed.variance, *(arm.variance for arm in mixed.components)) <= 0.3
    assert mixed.interval_scale == "skew_t"
    assert mixed._added == 0 and mixed.support.label == "experimental"
    assert difference("ey[1][S=0]", "ey[1][S=1]").interval_scale == "mover"
    assert fit["ate"].interval_scale == "mover"


def test_shared_first_regimen_node():
    from sklearn.linear_model import LinearRegression

    from cleverly.longitudinal import LTMLE

    rng = np.random.default_rng(334)
    n = 2400
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=n),
            "L": rng.normal(size=n),
            "A": rng.binomial(1, 0.5, n),
            "B": rng.binomial(1, 0.5, n),
            "Y": rng.binomial(1, 0.4, n),
        }
    )
    fit = LTMLE(
        {"one": (1, 1), "zero": (1, 0)},
        reference="zero",
        n_folds=1,
        simultaneous=False,
        random_state=0,
        outcome_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(frame, outcome="Y", treatment=("A", "B"), baseline=("W",), time_varying=((), ("L",)))
    e = next(e for k, e in fit.estimates.items() if k.startswith("ate"))
    assert e.interval_scale == "skew_t"
    assert e.components[0]._record.shared(e.components[1]._record)
    assert e.components[0]._record.population is e.components[1]._record.population


@pytest.mark.parametrize("replicate", [0, 1])
def test_fold_predictions_are_the_order(replicate):
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures

    from cleverly.interventions import Rule, Static

    rng = np.random.default_rng([66, 104, replicate])
    n = 6000
    k = rng.choice(3, n, p=[0.9467, 0.0033, 0.05])
    a = rng.binomial(1, np.full(n, 0.1))
    y = rng.binomial(1, np.array([0.2, 0.95, 0.04])[k])
    frame = pd.DataFrame(
        {"Y": y, "A": a, "S": (k > 0) * 1.0, "B": (k == 1) * 1.0, "V": rng.normal(size=n)}
    )

    def rule(h):
        return (np.asarray(h["S"]) == 0).astype(float)

    result = (
        TMLE(
            outcome_learner=make_pipeline(
                PolynomialFeatures(2, interaction_only=True),
                LogisticRegression(C=1e6, max_iter=500),
            ),
            treatment_learner=DummyClassifier(),
            random_state=0,
            cross_fit=True,
            n_folds=5,
            simultaneous=False,
            estimands=None,
            interventions=[Static(1), Rule(rule, name="rule", rule_kind="known")],
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["S", "V", "B"])
        .single()
    )
    e = next(e for name, e in result.estimates.items() if name.startswith("ate"))
    assert e.interval_scale == "skew_t"
    pop = e.components[0]._record.population
    if replicate == 1:
        assert e._added > 0
        from cleverly.sensitivity import omitted_variable_bounds

        end = omitted_variable_bounds(result, e.name, cf_y=0.0, cf_d=0.0, level=0.975)
        assert (end.ci_lower, end.ci_upper) == pytest.approx(e.ci)
    expected = 0.0
    for level in (0, 1):
        initial = result.nuisance.outcome.arms[float(level)]
        assert np.array_equal(initial, e.components[0]._record.predictions[0][:, level])
        subset = k > 0
        mass = subset.astype(float)
        g = pop.nodes[0].bounded[:, level]
        observed = np.where(a == level, y, np.nan)
        # Enumerate cut sets directly, without the implementation's cumulative sums.
        r = 0.0
        for order, value in ((1 / g, None), (initial, 1), (-initial, 0)):
            for cut in np.unique(order[subset]):
                keep = subset & ((order >= cut) | np.isclose(order, cut, atol=0, rtol=1e-9))
                outcomes = observed[keep & (a == level)]
                if len(outcomes) and not np.all(
                    outcomes == (outcomes[0] if value is None else value)
                ):
                    continue
                q = 1 - 0.025 ** (1 / len(outcomes)) if len(outcomes) else 1
                r = max(r, q * keep.sum() / n)
        residual = e.components[0]._record.residuals[0]
        credit = np.sum((mass * (a == level) * residual / g) ** 2) / n**2
        expected += max(0.0, (r / Z) ** 2 - credit)
    assert e._added == pytest.approx(expected, abs=1e-12)
    assert e.std_error**2 == pytest.approx(e.variance + expected)


def _records(item):
    assert item.components is not None
    one, zero = (arm._record for arm in item.components)
    assert one is not None and zero is not None
    assert "Missing or incompatible policy records" not in item.support.reason
    print(item.name, item.support.label, item.interval_scale, item._added)
    return one, zero


@pytest.mark.parametrize("route", ["in sample", "stacked CV-TMLE", "fold-evaluated"])
@pytest.mark.parametrize("calibrate", [False, True])
def test_response_order_and_tilt(route, calibrate):
    from tests.unit.test_missingness_tilt_targeted import (
        CONSTRUCTIONS,
        _fit,
        _tilt_targets,
        targeted_tilt_estimates,
    )

    result = _fit(calibrate_propensity=calibrate, **CONSTRUCTIONS[route])
    if route == "fold-evaluated":
        assert result["ate"].components is None
        one = result["ey1"]._record
        assert one is not None
    else:
        one, _ = _records(result["ate"])
    repeat = result.repeats[0]
    nuisance = repeat.nuisance
    rows = one.population.rows
    mechanism = result.fluctuations["mean"].variance_mechanism
    propensity = mechanism.unbounded_mean if calibrate else nuisance.propensity.values
    raw = propensity[rows] * nuisance.missingness[rows]
    assert not np.allclose(nuisance.missingness[:, 0], nuisance.missingness[:, 1])
    np.testing.assert_allclose(one.orders[0][1], raw)
    estimates, ok = targeted_tilt_estimates(
        result,
        repeat,
        list(_tilt_targets(result).values()),
        0.0,
        dict.fromkeys(result.data.arm_codes, 1.0),
    )
    assert ok
    if route != "fold-evaluated":
        _records(estimates["ate"])


@pytest.mark.parametrize("calibrate", [False, True])
def test_weighted_bound_replay(calibrate):
    from tests.unit.test_point_contrast_support import _fit, _frame

    frame = _frame()
    frame["weights"] = 1.0 + (frame.W > 0)
    fit = _fit(True, frame=frame, weights="weights", calibrate_propensity=calibrate)
    one, _ = _records(fit["ate"])
    assert np.ptp(one.population.weights) > 0
    repeat = fit.repeats[0]
    estimates, fluctuations = fit.estimator.retarget(
        fit.data, repeat.nuisance, estimands=("ate",), g_bounds=(0.2, 0.8)
    )
    after, _ = _records(estimates["ate"])
    np.testing.assert_allclose(
        after.population.nodes[0].bounded,
        fluctuations["mean"].variance_mechanism.mean
        if calibrate
        else repeat.nuisance.propensity.bounded((0.2, 0.8)),
    )
    assert np.any(one.population.nodes[0].bounded < 0.2)


@pytest.mark.parametrize(
    "row",
    [
        "G31.survival",
        "G31.competing",
        "G31.weighted",
        "G63.held.mtp",
        "G63.multinode.in_sample",
        "G49.in_sample",
    ],
)
def test_survival_records(row):
    from tests.unit.test_measured_targets import _fit

    result = _fit(row)
    contrasts = [e for e in result.estimates.values() if e.components]
    assert contrasts
    if row == "G49.in_sample":
        left, right = (
            result[f"cif_regimen[{arm}, relapse @ t=2]"]._record for arm in ("sep10", "sep01")
        )
        assert left.shared(right) and not left.identical(right)
    if row == "G63.held.mtp":
        assert all(e.support.label == "experimental" for e in contrasts)
    else:
        assert any(e.support.label == "supported" for e in contrasts)
    for e in contrasts:
        a, b = _records(e)
        for r in (a, b):
            assert len(r.residuals) == r.population.target[0]
            assert len(r.predictions) == len(r.chances) == len(r.residuals)


def test_retention_by_assigned_level():
    from tests.unit import _longitudinal_repeats_support as support

    fit, _ = support.fit_recording("ltmle")
    a, b = _records(fit["ate_regimen[treat_if_l2 vs never]"])
    mechanism = fit.repeats[0].mechanism
    for r, label in [(a, "treat_if_l2"), (b, "never")]:
        for k, (_, raw, omitted) in enumerate(r.orders):
            assert not omitted
            np.testing.assert_allclose(
                raw, mechanism.treatment_observed[k] * mechanism.censoring[k][label][:, None]
            )
    assert not np.allclose(a.orders[-1][1], b.orders[-1][1])


def test_learned_average_uses_all_splits():
    from tests.unit.test_learned_rule_fold_covariance_readers import (
        DIRECT,
        REPORTS,
        Static,
        effect_frame,
        fit,
    )

    result = fit(
        effect_frame(200, 6),
        repeats=3,
        interventions=[Static(1.0, name="all")],
        **REPORTS["stacked"],
    )
    e = result[DIRECT]
    a, b = _records(e)
    assert len(a.splits) == len(b.splits) == 3
    pieces = [hidden_variance(x, y, e.alpha) for x, y in zip(a.splits, b.splits, strict=True)]
    print(pieces)
    assert np.ptp(pieces) > 0
    assert e._added == pytest.approx(np.sqrt(pieces).mean() ** 2, abs=1e-14)


def test_only_one_split_distinguishes_the_policies():
    from cleverly.inference.influence import influence_variance
    from cleverly.interventions import Static
    from cleverly.interventions.learned import mean_over_splits
    from tests.unit import _learned_rule_support as law

    fit = law.fit(
        law.law_frame(700, 1),
        outcome_learner=law.misspecified_learner(),
        interventions=[Static(1)],
        reference="learned rule",
        repeats=2,
        cv_evaluation=False,
    )
    name = "ate_learned_rule[always 1 vs learned rule]"
    distinct, same = [draw.estimates[name] for draw in fit._repeats]
    assert distinct.support != same.support
    assert distinct._added > 0 and same._added == 0

    def combine(a, b):
        return mean_over_splits([{name: a}, {name: b}], variance=influence_variance)[name]

    for estimate in (fit[name], combine(same, distinct)):
        one, zero = _records(estimate)
        assert sum(a.identical(b) for a, b in zip(one.splits, zero.splits, strict=True)) == 1
        assert not one.identical(zero)
        assert estimate.support == distinct.support
        assert estimate.interval_scale == "skew_t"
        assert estimate._added == pytest.approx(distinct._added / 4)
    assert combine(same, same).support == same.support
    with pytest.raises(RuntimeError, match="support records"):
        combine(distinct, replace(same, support=replace(same.support, evidence=("unrelated",))))


def test_two_phase_records():
    from sklearn.linear_model import LinearRegression

    from cleverly import ATE, CausalStudy, PointTreatment
    from cleverly.datasets import make_binary_outcome

    data, _ = make_binary_outcome(n=1200, seed=3)
    data["pi"] = np.where(data.Y == 1, 0.8, 0.3)
    data["C"] = (np.random.default_rng(3).random(len(data)) < data.pi).astype(float)
    data.loc[data.C == 0, "W3"] = np.nan
    study = CausalStudy(
        data,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3"),
            phase_two="C",
            phase_one=("W1", "W2", "Y", "A"),
            sampling_probability="pi",
        ),
    )
    glm = LogisticRegression(max_iter=2000)
    result = study.estimate(
        ATE(),
        outcome_learner=glm,
        treatment_learner=glm,
        phase_one_learner=LinearRegression(),
        cross_fit=False,
        random_state=0,
    )
    a, b = _records(result["ate"])
    assert len(a.population.rows) == len(b.population.rows) == len(data)
    assert np.count_nonzero(a.population.weights) == data.C.sum()
    for mean, record in zip(result["ate"].components, (a, b), strict=True):
        assert replace(mean)._record is record
        np.testing.assert_array_equal(record.population.weights > 0, data.C == 1)


def test_stochastic_last_node_uses_follower_weights():
    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import LTMLE, DynamicRegimen
    from tests.unit import _longitudinal_repeats_support as support

    coin = Stochastic(lambda h: np.tile([0.6, 0.4], (len(h), 1)), "coin", density_kind="known")
    plans = {"never": (0, 0), "mix": DynamicRegimen("mix", (0, coin), rule_kind="known")}
    fit = LTMLE(plans, reference="never", **support._settings({})).fit(
        support.frame(), **support.COLUMNS
    )
    a, b = _records(fit["ate_regimen[mix vs never]"])
    assert a.orders[-1][2] and not b.orders[-1][2]
    np.testing.assert_allclose(a.orders[-1][1], fit.repeats[0].mechanism.treatment_observed[-1])
    assert not np.allclose(a.orders[-1][1], a.population.nodes[-1].raw)
    # An omitted response factor makes the second order essential even at the last node.
    n = 100
    x = np.arange(n)
    y = (x % 4 < 2).astype(float)
    y[:10] = 0
    one, zero = (_record(x % 2, y, p, g=np.where(x < 10, 0.01, 0.5)) for p in (0.6, 0.4))
    constant = np.full((n, 2), 0.5)
    one = replace(one, orders=((constant, constant, True),))
    zero = replace(zero, orders=((constant, constant, True),))
    expected = (5 * 0.2 / 0.01 / n * (1 - 0.025**0.2) / Z) ** 2
    assert hidden_variance(one, zero, 0.05) == pytest.approx(expected)


def test_composite_treatment_contributes_mass_without_following():
    from tests.unit.test_composite_missing_data import _oracle_fit

    result = _oracle_fit("two", guard=None)
    a, _ = _records(result["ate"])
    node = a.population.nodes[0]
    assert node.active.all() and np.any(node.taken < 0)
    assert np.all(np.isnan(a.population.outcome[node.taken < 0]))
    g = result.nuisance
    np.testing.assert_allclose(
        node.raw, g.propensity.values * g.treatment_observation[:, None] * g.missingness
    )


def test_point_modified_response_uses_policy_columns():
    from cleverly.interventions import ModifiedPolicy
    from tests.unit.test_missingness_tilt_targeted import _fit

    def treat(a, h):
        return np.ones_like(a)

    result = _fit(
        policies=[
            ModifiedPolicy("stay", apply=lambda a, h: a, policy_kind="known"),
            ModifiedPolicy("treat", apply=treat, policy_kind="known"),
        ],
        estimands=None,
    )
    e = next(e for e in result.estimates.values() if e.components)
    a, b = _records(e)
    g = result.nuisance
    for record in (a, b):
        if np.allclose(record.chances[0][:, 1], 1.0):
            np.testing.assert_allclose(
                record.orders[0][1][:, 1], g.propensity.values[:, 1] * g.missingness[:, -1]
            )
    assert any(np.allclose(r.chances[0][:, 1], 1.0) for r in (a, b))


def test_trimmed_hazard_keeps_records_and_curve_only_diagnostics():
    from tests.unit import _hazard_ratio_trim_support as law

    fit = law.fit_held(law.held_frame())
    contrasts = [e for e in fit.estimates.values() if e.components]
    assert len(contrasts) == 3
    for e in contrasts:
        a, b = _records(e)
        assert a.shared(b)
        assert not e.supplies_inference
        assert e._added == 0
        assert e.plugin_std_error**2 == pytest.approx(e.variance)


def test_stochastic_hazard_prediction_conditions_on_the_level():
    from tests.unit.test_longitudinal_ratio_trim_hazard import _captured_target, law

    frame = law.path_frame()
    with _captured_target() as calls:
        fit = law.fit_path(frame, ratio_trim=None)
    ((_, _, initial, inputs, _),) = calls
    record = fit["risk_regimen[mix @ t=2]"]._record
    assert record is not None
    # The two paths are (1, 0) and (1, 1). Only decision one averages over both.
    first, last = record.predictions
    active = record.population.nodes[1].active & (frame.A1.to_numpy() == 1)
    np.testing.assert_allclose(inputs.q[0, 0], [0.3, 0.7])
    np.testing.assert_allclose(first[:, 1], initial.incidence[:, 1, :, 0] @ [0.3, 0.7])
    assert not np.allclose(initial.hazards[active, 1, 0, 0], initial.hazards[active, 1, 1, 0])
    np.testing.assert_allclose(last[active], initial.hazards[active, 1, :, 0])


@pytest.mark.parametrize("share", [False, True])
def test_shared_masks(share):
    a, b = (arm._record for arm in _pair(shared=share).components)
    aligned = replace(b, population=replace(b.population, rows=a.population.rows))
    assert a.shared(aligned) == a.shared(b) == share


def test_longitudinal_prediction_at_each_treatment():
    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import LTMLE, DynamicRegimen
    from tests.unit import _longitudinal_repeats_support as support

    coin = Stochastic(lambda h: np.tile([0.6, 0.4], (len(h), 1)), "coin", density_kind="known")
    plans = {"never": (0, 0), "mix": DynamicRegimen("mix", (0, coin), rule_kind="known")}
    fit = LTMLE(plans, reference="never", **support._settings({})).fit(
        support.frame(), **support.COLUMNS
    )
    a, _ = _records(fit["ate_regimen[mix vs never]"])
    q = a.predictions[-1]
    mixed = next(v for v in fit.repeats[0].fits.values() if v.regimen.label == "mix")
    expected = mixed.steps[-1].initial_by_arm
    assert not np.allclose(expected[:, 0], expected[:, 1])
    np.testing.assert_array_equal(q, expected)


@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("cross_fit", [False, True])
def test_modified_level_predictions(levels, missing, cross_fit, tmp_path):
    import cleverly
    from cleverly.interventions import ModifiedPolicy, Static

    rng = np.random.default_rng(levels)
    n = 4000
    w = rng.normal(size=n)
    a = rng.choice(levels, n)
    frame = pd.DataFrame(
        {"W": w, "A": a, "Y": rng.binomial(1, 1 / (1 + np.exp(0.5 - 0.3 * w - a))).astype(float)}
    )
    lr = LogisticRegression(C=1e6)
    roles = {}
    settings = {}
    if missing:
        frame["D"] = rng.binomial(1, 1 / (1 + np.exp(-1.5 - 0.3 * w + 0.6 * a)))
        frame.loc[frame.D == 0, "Y"] = np.nan
        roles["delta"] = "D"
        settings["missingness_learner"] = lr

    def fit(**kw):
        return (
            TMLE(
                outcome_learner=lr,
                treatment_learner=lr,
                cross_fit=cross_fit,
                outcome_by_arm=cross_fit,
                simultaneous=False,
                random_state=0,
                estimands=None,
                **settings,
                **kw,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=["W"], **roles)
            .single()
        )

    def difference(estimates):
        return next(e for e in estimates.values() if e.components)

    policies = [
        ModifiedPolicy("stay", apply=lambda a, h: a, policy_kind="known"),
        ModifiedPolicy(
            "up",
            apply=lambda a, h: np.minimum(np.asarray(a, float) + 1, levels - 1),
            policy_kind="known",
        ),
    ]
    if missing and cross_fit:
        from cleverly.data import CausalData
        from cleverly.estimators._nuisance import fit_nuisances
        from cleverly.exceptions import CapabilityError

        with pytest.raises(CapabilityError, match="policy targets"):
            fit(policies=policies)
        # Both policy and regime targets refuse this composition. Compare
        # the two nuisance paths on a common set of validation rows.
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W"], delta="D")
        model = TMLE(cross_fit=True, random_state=0)
        settings = {
            "data": data,
            "outcome_learner": lr,
            "treatment_learner": lr,
            "missingness_learner": lr,
            "intermediate_learner": None,
            "folds": model._folds(data),
            "scaler": model._scaler(data),
            "outcome_by_arm": True,
        }
        static = fit_nuisances(**settings)
        fitted = fit_nuisances(**settings, policies=policies)
        np.testing.assert_allclose(fitted.record_missingness, static.missingness)
        for j, q in enumerate(fitted.record_predictions[None]):
            np.testing.assert_allclose(q, static.outcome.arms[j])
        return
    result = fit(policies=policies)
    static = fit(interventions=[Static(j) for j in range(levels)])
    expected = difference(static.estimates).components[0]._record
    e = difference(result.estimates)
    if not cross_fit and not missing:
        assert e._added < 0.01 * e.variance
        draw = result.estimator._bootstrap_point_estimates(
            result.data, None, result.config.estimands
        )
        assert draw[e.name] == pytest.approx((e.psi, np.sqrt(e.variance)))
    result.save(tmp_path / "policy")
    saved = cleverly.load(tmp_path / "policy")
    replay, _ = result.estimator.retarget(
        result.data,
        result.nuisance,
        estimands=result.config.estimands,
        conditions=result.config.support_conditions,
    )
    for actual in (e, difference(saved.estimates), difference(replay)):
        assert actual.ci == pytest.approx(e.ci)
        assert actual.support.label == e.support.label
        for record in _records(actual):
            use = record.chances[0] > 0
            np.testing.assert_allclose(
                np.asarray(record.predictions[0])[use],
                np.asarray(expected.predictions[0])[use],
                atol=1e-8,
            )
            for order, target in zip(record.orders[0][:2], expected.orders[0][:2], strict=True):
                np.testing.assert_allclose(order[use], target[use], atol=1e-8)


@pytest.mark.parametrize("route", ["intermediate", "strata", "fold"])
def test_modified_level_routes(route):
    from cleverly.interventions import ModifiedPolicy, Static

    rng = np.random.default_rng(334)
    n = 2400
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    z = rng.binomial(1, 0.25 + 0.5 * a)
    frame = pd.DataFrame(
        {"W": w, "A": a, "Z": z, "Y": rng.binomial(1, 0.1 + 0.3 * a + 0.2 * z), "S": w > 0}
    )
    roles = (
        {"intermediate": "Z"}
        if route == "intermediate"
        else {"strata": ["S"]}
        if route == "strata"
        else {}
    )
    lr = LogisticRegression()

    def fit(**options):
        return TMLE(
            outcome_learner=lr,
            treatment_learner=lr,
            cross_fit=route == "fold",
            cv_evaluation=route == "fold",
            random_state=0,
            simultaneous=False,
            estimands=None,
            **options,
        ).fit(frame, outcome="Y", treatment="A", covariates=["W", "S"], **roles)

    policies = [
        ModifiedPolicy("stay", apply=lambda a, h: a, policy_kind="known"),
        ModifiedPolicy("up", apply=lambda a, h: np.ones_like(a), policy_kind="known"),
    ]
    shifted = fit(policies=policies)
    static = fit(interventions=[Static(0), Static(1)])
    for level, result in shifted.items():
        ref = static[level]
        if route == "fold":
            # The fold average carries the records of its means. Read
            # them through the public post-fit difference.
            means = [k for k, e in result.estimates.items() if e._record is not None]
            assert len(means) == 2
            contrasts = [result.contrast(lambda p: p[1] - p[0], means)]
            base = next(e._record for e in ref.estimates.values() if e._record is not None)
        else:
            contrasts = [e for e in result.estimates.values() if e.components]
            base = next(e for e in ref.estimates.values() if e.components).components[0]._record
        order = np.argsort(base.population.rows)
        assert contrasts
        if route == "strata":
            assert any(len(e.components[0]._record.population.rows) < n for e in contrasts)
        for contrast in contrasts:
            for record in _records(contrast):
                take = order[record.population.rows]
                np.testing.assert_allclose(record.predictions[0], base.predictions[0][take])
                np.testing.assert_allclose(record.orders[0][1], base.orders[0][1][take])
        if route == "intermediate":
            assert len(shifted) == 2
            model = result.estimator
            args = (result.data, result.config.estimands, [(result.nuisance.folds, 0)])
            one = model._point_memory_prediction(*args, levels=1)
            both = model._point_memory_prediction(*args, levels=2)
            assert both.counts.keys - one.counts.keys == result.data.n_arms
