"""Final scored rows of two plans with a constant treatment level."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from cleverly.inference import _hidden as h
from cleverly.inference.delta import reference_quantile


def crossing(delta=0.0, *, rng=None, reverse=False):
    i = np.arange(64)
    a, b, z, t = (i // 2**j % 2 for j in range(4))
    w = np.ones(64)
    outcome = (a * t).astype(float)
    early = i < 0
    g = np.full((64, 2), 0.5)
    x = np.full(64, 0.5)
    y = np.ones(64)
    if rng is not None:
        early = i % 13 == 0
        w = rng.uniform(0.01, 4, 64)
        w[4] = 0.0
        outcome[i % 7 == 0] = np.nan
        outcome[early] = 1
        g *= rng.uniform(0.2, 1, (64, 1))
        x, y = rng.uniform(0.1, 0.9, (2, 64))
    if reverse:
        a, b = b, a
    active = ~early
    nodes = (h.Node(a, g, g, w > 0), h.Node(np.where(active, b, -1), g, g, active))
    pop = h.Population(i, w, outcome, (2, None), nodes)
    q = np.full_like(g, 0.2)

    def plan(u, v):
        chance = tuple(np.column_stack((p, 1 - p)) for p in (u, v))
        score = w * chance[0][i, a] * chance[1][i, b] / g[i, a] / g[i, b]
        return h.PolicyRecord(
            pop,
            chance,
            (q, q),
            (np.zeros(64), np.nan_to_num(outcome - 0.2)),
            final_score=np.where(active & np.isfinite(outcome), score, 0.0),
        )

    return plan(x, y), plan(np.where(z, x, x - delta), 1 - y)


@pytest.mark.parametrize("delta", [0.0, 1e-7])
def test_full_group(delta):
    a, b = crossing(delta)
    for x, y in ((a, b), (b, a)):
        old = h.hidden_variance(x, y, 0.05)
        rows = x.population.nodes[0].taken == 0
        full = 0.0
        for rec in (x, y):
            m = abs(x.final_score - y.final_score)[rows & (rec.final_score != 0)]
            ordered = np.sort(m)[::-1]
            reach = max(np.cumsum(ordered) * (1 - 0.025 ** (1 / np.arange(1, len(m) + 1))))
            full += (reach / 64 / reference_quantile(0.05)) ** 2
        got = h.hidden_variance(x, y, 0.05, level_counts=(1, 1))
        assert old < 1e-12 and got >= full - 1e-15
        assert got == pytest.approx((np.sqrt(old) + np.sqrt(full)) ** 2, abs=1e-15)
        assert np.isnan(
            h.hidden_variance(x, replace(y, final_score=None), 0.05, level_counts=(1, 1))
        )
        assert np.isnan(h.hidden_variance(x, replace(y, natural=True), 0.05, level_counts=(1, 1)))


def test_contained_once():
    a, b, c = np.eye(3, dtype=bool)
    levels = [(a | b, 0.2), (b | c, 0.9)]
    assert h._replace_levels(levels, [(b, 0.4), (a, 0.1), (a | c, 0.3)]) == pytest.approx(1.7)
    assert h._replace_levels([(a, 0.9)], [(a, 0.4)]) == 0.9


def test_weights_and_crossing():
    rng = np.random.default_rng(719058628)
    for j in range(60):
        a, b = crossing(rng.choice([0, 1e-13, 1e-6, 0.05]), rng=rng, reverse=bool(j % 2))
        slopes = ((1.0, -1.0), (2.0, -2.1), (5.1, -4.9))[j % 3]
        old = h.hidden_variance(a, b, 0.05, slopes)
        got = h.hidden_variance(a, b, 0.05, slopes, level_counts=(1, 1))
        reverse = h.hidden_variance(b, a, 0.05, (-slopes[1], -slopes[0]), level_counts=(1, 1))
        assert got == pytest.approx(reverse, rel=1e-12)
        mask = a.population.nodes[j % 2].taken == 0
        net = abs(slopes[0] * a.final_score + slopes[1] * b.final_score)
        m = net[mask & (net != 0)]
        scale = a.population.weights.sum() * reference_quantile(0.05)
        order = np.sort(m)[::-1]
        reaches = (1 - 0.025 ** (1 / np.arange(1, len(m) + 1))) * np.cumsum(order)
        full = (max(reaches) / scale) ** 2
        assert got >= max(old, full) - 1e-14
        with patch.object(
            h, "_replace_levels", lambda groups, items: sum(v for _, v in groups + items)
        ):
            high = h.hidden_variance(a, b, 0.05, slopes, level_counts=(1, 1))
        assert got <= high + 1e-14


@pytest.mark.parametrize("route", ["rule", "long"])
@pytest.mark.parametrize("kind", ["rr", "or"])
def test_level_pair_ratio(route, kind, tmp_path):
    import cleverly
    from cleverly.inference import Transform
    from cleverly.inference.influence import bootstrap_is_diagnostic, interval_reference
    from cleverly.inference.multiplier import band_member
    from cleverly.inference.results import smooth_contrast, transform_estimate
    from tests.unit.test_constant_level import _positive_pair, _transform_fit

    r = _transform_fit(route)
    names = _positive_pair(r)
    a, b = (r[n] for n in names)
    assert a.supplies_inference and b.supplies_inference
    assert not a._restored and b._restored and b._added > 0
    assert a._as_input().supplies_inference and not b._as_input().supplies_inference
    e = r.ratio(*names, kind=kind)
    assert e._restored and e._added > 0
    assert not band_member(e) and bootstrap_is_diagnostic(e)
    assert e.components is None and "0 events" in e.support.reason

    def grad(v):
        return 1 / v if kind == "rr" else 1 / (v * (1 - v))

    slopes = grad(a.psi), -grad(b.psi)
    np.testing.assert_allclose(
        e.influence_curve, slopes[0] * a.influence_curve + slopes[1] * b.influence_curve
    )
    expected = h.hidden_variance(
        a._record, b._record, e.alpha, slopes, level_counts=(len(a._level_hits), len(b._level_hits))
    )
    assert e.std_error**2 == pytest.approx(e.variance + expected)
    path = tmp_path / "fit.pkl"
    r.save(path)
    saved = cleverly.load(path)
    assert saved.ratio(*names, kind=kind).ci == e.ci
    inverse = saved.ratio(*names[::-1], kind=kind)
    assert inverse.ci == pytest.approx(tuple(1 / x for x in e.ci[::-1]))
    assert inverse.pvalue == pytest.approx(e.pvalue)
    assert inverse._added == pytest.approx(e._added)
    assert not replace(e, psi=e.psi * 1.2).supplies_inference
    assert not replace(e, _level_records=()).supplies_inference
    assert not replace(e, influence_curve=-e.influence_curve).supplies_inference
    assert not replace(e, _ratio_pair=(a, b, "other")).supplies_inference
    assert not transform_estimate(e, Transform.log()).supplies_inference
    assert not smooth_contrast({"r": e}, lambda p: 3 * p[0], ["r"], n=e.n).supplies_inference
    # The same point and spread give the ratio's own interval on its own scale.
    same = interval_reference(e, psi=e.psi, std_error=np.sqrt(e.variance))
    assert same.interval_scale == e.interval_scale == "log_skew_t"
    assert (same.lower, same.upper) == pytest.approx(e.ci)
    for spread in [None, 0.04]:
        ref = interval_reference(e, psi=1.1, std_error=spread)
        assert ref.std_error**2 == pytest.approx(
            (e.variance if spread is None else spread**2) + expected
        )
        assert 0 < ref.lower < 1.1 < ref.upper


def test_level_pair_excluded():
    from tests.unit.test_constant_level import _positive_pair, _transform_fit

    r = _transform_fit("coin")
    for kind in ("rr", "or"):
        assert not r.ratio(*_positive_pair(r), kind=kind).supplies_inference


def test_level_pair_event():
    """A previous event at level one cannot make its final risk set vary."""
    import pandas as pd
    from sklearn.dummy import DummyClassifier, DummyRegressor

    from cleverly.longitudinal import LTMLE, DynamicRegimen

    i = np.arange(2400)
    a, b, s = (i // 2**j % 2 for j in range(3))
    earlier = i // 8 % 17 == 0
    event = earlier | ((a == 0) & (i // 8 % 11 == 0))
    d = pd.DataFrame(
        {
            "A": a,
            "B": np.where(earlier, np.nan, b),
            "S": s,
            "E": earlier.astype(int),
            "Y": event.astype(int),
        }
    )
    mix = DynamicRegimen("mix", (lambda h: np.asarray(h["S"]), 1), rule_kind="known")
    r = LTMLE(
        {"mix": mix, "fixed": (0, 1)},
        reference="fixed",
        n_folds=1,
        random_state=719058629,
        treatment_learner=DummyClassifier(),
        outcome_learner=DummyClassifier(),
        pseudo_learner=DummyRegressor(),
        simultaneous=False,
    ).fit(d, treatment=["A", "B"], baseline=["S"], outcome=["E", "Y"])
    names = [
        next(n for n in reversed(list(r.estimates)) if n.startswith("risk_") and label in n)
        for label in ("mix", "fixed")
    ]
    top, bottom = (r[n] for n in names)
    assert top._level_hits and not bottom._level_hits
    x, y = top._record, bottom._record
    assert np.all(x.final_score[earlier] == 0)
    mask = (a == 1) & (s == 1) & (b == 1) & ~earlier
    assert (earlier & (a == 1) & (s == 1)).any()
    for kind in ("rr", "or"):
        e = r.ratio(*names, kind=kind)
        assert e._restored

        def slope(p, kind=kind):
            return 1 / p if kind == "rr" else 1 / (p * (1 - p))

        g = (slope(top.psi), -slope(bottom.psi))
        [(rows, v)] = h._full_levels(x, y, e.alpha, g, (1, 0))
        np.testing.assert_array_equal(rows, mask)
        assert e._added >= v > 0
        assert r.ratio(*names[::-1], kind=kind)._added == pytest.approx(e._added)

    # A spacing scales the returned interval and its hidden variance, and changes no decision.
    from cleverly.inference.results import linear_functional
    from tests.unit.test_restricted_mean_estimand import _same_units

    def gain(weight, order=names, estimates=r.estimates):
        return linear_functional(
            estimates,
            {order[0]: weight, order[1]: -weight},
            n=top.n,
            name="gain",
            scale="difference",
            support_kind="restricted_mean_difference",
            own_target=True,
        )

    alone = {name: r[name] for name in names}
    for estimates in (r.estimates, alone):
        unit = gain(1.0, estimates=estimates)
        assert unit._restored and unit._added > 0
        for weight in (7.0, 1 / 7, 365.25):
            scaled = gain(weight, estimates=estimates)
            assert scaled._restored
            _same_units(unit, scaled, weight)
    for weight in (1.0, 7.0):
        assert gain(-weight).ci == tuple(-x for x in reversed(gain(weight).ci))


def test_level_pair_overlap():
    """Neither plan's scored set contains the other. The common prefix changes the weights."""
    a, b = crossing()
    i = a.population.rows
    first, last = a.population.nodes

    def arm(template, p, q, omit):
        final = np.where(omit, last.taken, q)
        chance = (np.tile([p, 1 - p], (len(i), 1)), np.column_stack((final, 1 - final)))
        coef = 4 * chance[0][i, first.taken] * chance[1][i, last.taken]
        return replace(template, chances=chance, final_score=coef)

    x = arm(a, 0.5, 0.7, i % 3 == 0)
    y = arm(b, 0.15, 0.4, i % 5 == 0)
    g = (1.0, -1.0)
    both = first.taken == 0
    masks = [both & (i % j != 0) for j in (3, 5)]
    net = x.final_score - y.final_score
    assert np.min(net[both]) < 0 < np.max(net[both])
    for one, zero in ((x, y), (y, x)):
        groups = h._full_levels(one, zero, 0.05, g, (1, 1))
        assert len(groups) == 2
        for f in masks:
            [v] = [v for rows, v in groups if np.array_equal(rows, f)]
            m = np.abs(net[f])
            reach = h._cuts(m, m, np.zeros_like(m), np.full_like(m, 0.2), 0.05)
            assert v == pytest.approx((reach / len(i) / reference_quantile(0.05)) ** 2)
        got = h.hidden_variance(one, zero, 0.05, g, level_counts=(1, 1))
        assert got >= sum(v for _, v in groups)


def _adaptive_records(rng=None):
    # Both policies put positive mass on some, but not all, followers of arm zero.
    # Their probabilities agree there while their targeted mechanisms differ.
    i = np.arange(96)
    a = i % 2
    v = i // 2 % 2
    w = np.ones(96) if rng is None else rng.uniform(0.01, 5, len(i))
    p = h.AdaptivePopulation(i, w, a, v.astype(float), np.full((96, 2), 0.5))

    def record(b):
        if rng is None:
            u = np.where(a, 0.2 + 0.3 * b, 0.6)
            g = np.full((96, 2), 0.25 + 0.25 * b)
        else:
            u = rng.uniform(0.01, 0.99, len(i))
            u[i % 7 == 0] = 0.5
            u[i % (5 + b) == 0] = 0
            g = rng.uniform(0.1, 0.95, (96, 2))
        u[(a == 0) & (v == 1)] = 0
        prob = np.column_stack((u, 1 - u))
        prediction = np.full_like(g, 0.2)
        load = np.where(a[:, None] == [0, 1], (prob * p.outcome[:, None] - prediction) / g, 0.0)
        return h.AdaptiveRecord(p, prob, g, prediction, load)

    return record(0), record(1)


def test_adaptive_equal_chances():
    x, y = _adaptive_records()
    # 24 zero-outcome rows have net coefficient .6/.25 - .6/.5 = 1.2.
    full = (24 * 1.2 * (1 - 0.025 ** (1 / 24)) / 96 / reference_quantile(0.05)) ** 2
    old = h.adaptive_variance(x, y, 0.05)
    for left, right in ((x, y), (y, x)):
        got = h.adaptive_variance(left, right, 0.05, level_count=2)
        assert got == pytest.approx(old + full, abs=1e-15)
        assert h.adaptive_variance(left, right, 0.05, level_count=1) is None
    missing = replace(y, effective=y.effective.copy())
    missing.effective[0, 0] = np.nan
    assert h.adaptive_variance(x, missing, 0.05, level_count=2) is None
    same = replace(y, effective=x.effective)
    assert h.adaptive_variance(x, same, 0.05, level_count=2) == h.adaptive_variance(x, same, 0.05)


def test_adaptive_overlap():
    rng = np.random.default_rng(719058636)
    for _ in range(50):
        x, y = _adaptive_records(rng)
        w = x.population.weights
        net = w * abs(x.chances[:, 0] / x.effective[:, 0] - y.chances[:, 0] / y.effective[:, 0])
        full = 0.0
        seen = set()
        for r in (x, y):
            mask = (x.population.taken == 0) & (r.chances[:, 0] > 0) & (net > 0)
            if mask.tobytes() in seen:
                continue
            seen.add(mask.tobytes())
            order = np.sort(net[mask])[::-1]
            reach = max(np.cumsum(order) * (1 - 0.025 ** (1 / np.arange(1, len(order) + 1))))
            full += (reach / w.sum() / reference_quantile(0.05)) ** 2
        old = h.adaptive_variance(x, y, 0.05)
        got = h.adaptive_variance(x, y, 0.05, level_count=2)
        assert max(old, full) - 1e-14 <= got <= old + full + 1e-14
        assert got == pytest.approx(h.adaptive_variance(y, x, 0.05, level_count=2), rel=1e-12)


@pytest.mark.parametrize("missing", [False, True])
def test_adaptive_saved_level(missing):
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from cleverly.estimators import AdaptiveIPTW
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference.multiplier import band_member
    from cleverly.interventions import Rule, Static

    rng = np.random.default_rng(719058637)
    n = 1200
    s = rng.binomial(1, 0.12, n)
    a = rng.binomial(1, 0.22, n)
    y = np.where(s * a, 0, rng.binomial(1, 0.25, n)).astype(float)
    data = pd.DataFrame(
        {"A": a, "Y": y, "S": s, "Z": np.arange(n) % 2, "w": rng.uniform(0.1, 3, n)}
    )
    if missing:
        data.loc[data.index % 17 == 0, "Y"] = np.nan
        data["observed"] = data.Y.notna().astype(int)
    est = AdaptiveIPTW(
        interventions=[
            Static(0, name="never"),
            Rule(lambda w: np.asarray(w["S"]), name="mix", rule_kind="known"),
        ],
        cross_fit=True,
        n_folds=3,
        random_state=719058638,
        simultaneous=False,
        reduced_outcome_learner=DummyClassifier(),
        **({"missingness_learner": DummyClassifier()} if missing else {}),
    )
    r = est.fit(
        data,
        delta="observed" if missing else None,
        outcome="Y",
        treatment="A",
        covariates=["S", "Z"],
        treatment_probabilities=np.tile([0.78, 0.22], (n, 1)),
        strata=["Z"],
        weights="w",
        mechanism_law="target",
    ).single()
    saved = loads(dumps(r))
    pairs = [e for k, e in saved.estimates.items() if k.startswith("ate")]
    assert len(pairs) == 3
    if missing:
        assert all(not e.supplies_inference and not e._adaptive_pair for e in pairs)
        return
    for e in pairs:
        assert e._restored and not band_member(e)
        assert e.ci == r[e.name].ci
        assert not replace(e, _adaptive_pair=None).supplies_inference
        assert not replace(e, _level_records=()).supplies_inference
        suffix = e.name.split("]", 1)[1]
        names = ["ey_regime[" + arm + "]" + suffix for arm in ("mix", "never")]
        assert not saved[names[0]].supplies_inference
        later = saved.contrast(lambda v: v[0] - v[1], names)
        assert later._restored and later._added == e._added
        # The contrast path applies its own leverage factor to the curve variance.
        assert later.variance == pytest.approx(e.variance * later.leverage.multiplier)
        assert saved.contrast(lambda v: v[1] - v[0], names)._added == pytest.approx(e._added)
        assert not saved.contrast(lambda v: 2 * (v[0] - v[1]), names).supplies_inference
    again, _ = est.retarget(
        saved.data, saved.nuisance, estimands=["ate_regime"], g_bounds=(0.3, 0.7)
    )
    for e in pairs:
        v = again[e.name]
        assert v._restored
        assert v._added == h.adaptive_variance(*v._adaptive_pair, v.alpha, level_count=1)


def test_eight_shared_followers():
    i = np.arange(2400)
    a, b = i % 2, (i < 8).astype(int)
    y = ((i >= 8) & (i % 4 < 2)).astype(float)
    g = np.full((i.size, 2), 0.5)
    active = np.ones_like(i, dtype=bool)
    nodes = (h.Node(a, g, g, active), h.Node(b, g, g, active))
    pop = h.Population(i, np.ones_like(y), y, (2, None), nodes)
    q = np.full_like(g, 0.2)

    def plan(first, last):
        u = np.where(b, np.where(a, first, 1 - first), 0.5)
        v = np.where(b, last, 0.5)
        chance = tuple(np.column_stack((1 - p, p)) for p in (u, v))
        return h.PolicyRecord(
            pop,
            chance,
            (q, q),
            (np.zeros_like(y), y - 0.2),
            final_score=4 * chance[0][i, a] * chance[1][i, b],
        )

    x = plan(np.where(i < 4, 0.999, 0.001), 1)
    z = plan(np.where(i < 4, 0.001, 0.999), 0.5)
    net = x.final_score - z.final_score
    np.testing.assert_allclose(net[:8], [3.994] * 4 + [-1.994] * 4)
    reach = max(4 * 3.994 * (1 - 0.025**0.25), 4 * (3.994 + 1.994) * (1 - 0.025**0.125))
    full = (reach / i.size / reference_quantile(0.05)) ** 2
    for left, right in ((x, z), (z, x)):
        groups = h._full_levels(left, right, 0.05, (1.0, -1.0), (1, 1))
        assert len(groups) == 1 and groups[0][1] == pytest.approx(full, abs=1e-15)
        assert h.hidden_variance(left, right, 0.05, level_counts=(1, 1)) >= full - 1e-15


def test_mixed_adaptive_median(tmp_path):
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    import cleverly
    from cleverly.estimators import AdaptiveIPTW
    from cleverly.inference import Transform, median_estimates
    from cleverly.inference.results import median_derived, smooth_contrast, transform_estimate
    from cleverly.interventions import Rule, Static

    i = np.arange(800)
    a, s = i % 2, i // 2 % 4
    data = pd.DataFrame(
        {"A": a, "S": s, "Y": ((a == 1) & (s == 0) | (i // 8 % 4 == 0)).astype(int)}
    )

    def split(limit):
        # Only the narrower rule has a constant treated level.
        est = AdaptiveIPTW(
            interventions=[
                Static(0, name="never"),
                Rule(
                    lambda w: (np.asarray(w["S"]) < limit).astype(int),
                    name="mix",
                    rule_kind="known",
                ),
            ],
            cross_fit=True,
            n_folds=5,
            random_state=81227090 + limit,
            simultaneous=False,
            reduced_outcome_learner=DummyClassifier(),
        )
        return est.fit(
            data,
            outcome="Y",
            treatment="A",
            covariates=["S"],
            treatment_probabilities=np.full((len(i), 2), 0.5),
        ).single()

    ordinary, restored = split(2), split(1)
    name = next(k for k in ordinary.estimates if k.startswith("ate"))
    assert ordinary[name]._adaptive_checked and not ordinary[name]._restored
    assert restored[name]._restored
    # Pool before fit-level support is attached. Read the stored median for
    # the ratio and the original splits for the transformed interval.
    for first, second in ((ordinary, restored), (restored, ordinary)):
        draws = (first._repeats[0], second._repeats[0])
        pooled = median_estimates([draw.estimates for draw in draws])
        result = replace(first, estimates=pooled, _repeats=draws)
        path = tmp_path / "median.pkl"
        result.save(path)
        for fit in (result, cleverly.load(path)):
            e = fit[name]
            assert e.supplies_inference and e.ci == pooled[name].ci
            with pytest.raises(ValueError):
                transform_estimate(e, Transform.log())
            mapped = median_derived(
                [draw.estimates for draw in fit._repeats],
                lambda estimates: estimates[name],
                transform=Transform.log(),
            )
            assert mapped.inference == restored[name]._level_loss
            ratio = smooth_contrast(
                fit.estimates,
                lambda v: v[0] / v[1],
                [name, "ey_regime[never]"],
                n=e.n,
                scale="ratio",
            )
            assert ratio.inference == restored[name]._level_loss
            assert e._restored and e._level_hits == restored[name]._level_hits


def test_early_group_and_last_level_overlap():
    # X and Z choose these two-visit paths. Only row 0 follows X in
    # both the early gap (rows 0-2) and the flat final level (0, 3, 4).
    x = np.array([[1, 1], [1, 0], [1, 0], [0, 1], [0, 1], [0, 0], [0, 0], [1, 0]])
    z = np.column_stack((np.arange(8) >= 3, np.zeros(8, dtype=int)))
    a = np.array([1, 0, 0, 1, 1, 0, 0, 1])
    b = np.array([1, 0, 0, 0, 0, 0, 0, 0])
    y = np.array([0, 0, 1, 0, 1, 0, 1, 1], float)
    i = np.arange(8)

    def node(taken, prob):
        g = np.tile([1 - prob, prob], (8, 1))
        return h.Node(taken, g, g, i >= 0)

    pop = h.Population(i, np.ones(8), y, (2, None), (node(a, 0.5), node(b, 2 / 3)))

    def plan(path):
        u, v = path.T
        q = np.full((8, 2), 0.1)
        score = np.where((a == u) & (b == v), np.where(b, 3.0, 6.0), 0.0)
        return h.PolicyRecord(
            pop, (np.eye(2)[u], np.eye(2)[v]), (q, q), (np.zeros(8), y - 0.1), final_score=score
        )

    left, right = plan(x), plan(z)
    for one, zero, counts in ((left, right, (1, 0)), (right, left, (0, 1))):
        amount = h.hidden_variance(one, zero, 0.05, level_counts=counts)
        # One zero gives a .975 limit for a common risk on all five people.
        assert 8 * reference_quantile(0.05) * np.sqrt(amount) >= 5 * 0.975


def test_one_restored_level_reading():
    from tests.unit.test_constant_level import _positive_pair, _transform_fit

    def contrasts(hit):
        fit = _transform_fit("long", hit)
        names = _positive_pair(fit)
        yield next(e for e in fit.estimates.values() if e.scale == "difference")
        for kind in ("rr", "or"):
            yield fit.ratio(*names, kind=kind)

    records = []
    for e in contrasts(True):
        assert e._restored
        [record] = [v for v in e.cautions if v.code == "few_events"]
        assert record.count == 0 and "level 1" in record.where
        assert "Nobody among the 300" in record.sentence()
        assert not any("unseen outcomes" in note for note in e.assumptions)
        records.append(record)
        assert record not in replace(e, _level_loss=None).cautions
    assert records[0] == records[1] == records[2]
    for e in contrasts(False):
        assert not e._restored and e._added
        assert "Variance for unseen outcomes was added." in e.assumptions
        assert records[0] not in e.cautions


def _gain(estimates, order, weight):
    from cleverly.inference.results import linear_functional

    return linear_functional(
        estimates,
        {order[0]: weight, order[1]: -weight},
        n=estimates[order[0]].n,
        name="gain",
        scale="difference",
        support_kind="restricted_mean_difference",
        own_target=True,
    )


SPACINGS = (0.5, 1 / 3, 2.0, 30.0, 365.0, 1e-6)


@pytest.fixture(scope="module")
def spaced():
    """One panel whose first decision leaves a constant level, at spacing 1 and at others."""
    import pandas as pd
    from sklearn.dummy import DummyClassifier, DummyRegressor

    from cleverly.longitudinal import LTMLE, DynamicRegimen

    i = np.arange(480)
    a, b, s, z = i % 2, i // 2 % 2, i // 4 % 2, i // 8
    event = (z % 7 < 1 + a + s) & ~((a == 1) & (s == 1))
    frame = pd.DataFrame(
        {
            "A": a,
            "B": np.where(event, np.nan, b),
            "S": s,
            "E": event.astype(int),
            "Y": (event | (z % 11 == 2)).astype(int),
        }
    )
    mix = DynamicRegimen("mix", (lambda h: np.asarray(h["S"]), 1), rule_kind="known")

    def engine(horizon, bootstrap=0):
        return LTMLE(
            {"mix": mix, "fixed": (0, 1)},
            reference="fixed",
            n_folds=1,
            random_state=6137,
            treatment_learner=DummyClassifier(),
            outcome_learner=DummyClassifier(),
            pseudo_learner=DummyRegressor(),
            simultaneous=False,
            restricted_horizons=(horizon,),
            n_bootstrap=bootstrap,
        )

    columns = {"treatment": ["A", "B"], "baseline": ["S"], "outcome": ["E", "Y"]}
    unit = engine(2, 8).fit(frame, **columns)

    def at(d, bootstrap=0):
        return engine(2 * d, bootstrap).fit(replace(unit.data, time_grid=(d, 2 * d)))

    return unit, at


@pytest.mark.parametrize("d", [1e-90, 1e-150])
@np.errstate(invalid="ignore")  # Preliminary contrasts lack the level record.
def test_tiny_spacing_preserves_the_level_interval(spaced, d):
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.longitudinal.estimator import _refit_bound

    unit, at = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    ref = unit["ate_regimen[mix vs fixed @ t=1]"]
    assert ref._added == pytest.approx(5.9642242e-5, rel=1e-8)

    def check(pair, sign, spacing):
        assert pair._restored and pair._added > 0
        np.testing.assert_allclose(
            [
                sign * pair.psi / spacing,
                pair.std_error / spacing,
                pair._added / spacing**2,
                sign * pair.acceleration,
                pair.small_sample_df,
                *sorted(sign * x / spacing for x in pair.ci),
            ],
            [ref.psi, ref.std_error, ref._added, ref.acceleration, ref.small_sample_df, *ref.ci],
            rtol=2e-12,
            atol=1e-14,
        )

    fresh = at(d)
    saved = loads(dumps(fresh))
    for result in (fresh, saved):
        check(result["rmst_regimen[mix vs fixed @ t=2]"], -1, d)
        check(result["rmtl_regimen[mix vs fixed @ t=2]"], 1, d)
        for sign, order in ((1, names), (-1, names[::-1])):
            check(result.contrast(lambda x: x[0] - x[1], order), sign, 1.0)
    replay = _refit_bound(saved, saved.repeats[0], (0.01, 1.0))
    for estimates in (replay.estimates, dict(reversed(saved.estimates.items()))):
        for sign in (1, -1):
            check(_gain(estimates, names, sign * d), sign, d)


def test_subnormal_level_variance_stays_withheld(spaced):
    _, at = spaced
    with np.errstate(invalid="ignore"):
        result = at(1e-160)
    for kind in ("rmst", "rmtl"):
        pair = result[f"{kind}_regimen[mix vs fixed @ t=2]"]
        assert 0 < pair.variance < np.finfo(float).tiny
        assert not pair.supplies_inference


@pytest.mark.parametrize("d", SPACINGS)
def test_spacing_of_a_stored_pair(spaced, d):
    """Either order of the plans gives d times the interval at spacing 1."""
    from tests.unit.test_restricted_mean_estimand import _same_units

    unit, at = spaced
    days = at(d)
    for plans in (("mix", "fixed"), ("fixed", "mix")):
        one = unit.rmtl(plans[0], 2, versus=plans[1])
        other = days.rmtl(plans[0], 2 * d, versus=plans[1])
        assert one._restored and one._added > 0 and other._restored
        assert other.bounds == (-d, d)
        _same_units(one, other, d)
        assert other._hidden / d**2 == pytest.approx(one._hidden, rel=1e-11)
        assert other.variance_source == one.variance_source


def test_spacing_of_a_stored_pair_ignores_what_else_is_stored(spaced):
    from tests.unit.test_restricted_mean_estimand import _same_units

    unit, at = spaced
    days = at(30.0)
    risks = ["risk_regimen[fixed @ t=1]", "risk_regimen[mix @ t=1]"]
    rates, kept = days.estimates, {}
    kept["forward"], kept["backward"] = dict(rates), dict(reversed(rates.items()))
    # Without the difference of the risks only the restricted means are left. One of them keeps
    # no interval and comes first or last.
    means = {n: e for n, e in rates.items() if not n.startswith("ate_")}
    kept["means"], kept["means_backward"] = means, dict(reversed(means.items()))
    for order in (risks, risks[::-1]):
        one = _gain(unit.estimates, order, 1.0)
        assert one._restored
        for estimates in kept.values():
            for weight in (1.0, 2.0, 30.0):
                other = _gain(estimates, order, weight)
                assert other._restored
                _same_units(one, other, weight)


@pytest.mark.parametrize("change", ["separated", "records", "diagnostic"])
def test_a_stored_pair_refused_for_its_own_reason_withholds(spaced, change):
    unit, _ = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    pair = {n: unit[n] for n in names}
    good = _gain(unit.estimates, names, 1.0)
    bad = {
        "separated": {"inference": "separated_score_plugin", "_level_loss": None},
        "records": {"_level_records": ()},
        "diagnostic": {"_fold_diagnostic": True},
    }[change]
    stored = {"good": good, "bad": replace(good, **bad)}
    for estimates in (stored, dict(reversed(stored.items()))):
        for order in (names, names[::-1]):
            for d in (1.0, 2.0):
                assert _gain({**pair, "good": good}, order, d).supplies_inference
                assert not _gain({**pair, **estimates}, order, d).supplies_inference
                # The same risks under other names.
                alias = {"a": pair[order[0]], "b": pair[order[1]]}
                assert _gain({**alias, "good": good}, ["a", "b"], d).supplies_inference
                assert not _gain({**alias, **estimates}, ["a", "b"], d).supplies_inference


def test_a_stored_pair_of_older_risks_is_not_read(spaced):
    """The fixed risk has another curve now, so the stored variance is not the one of this pair."""
    unit, _ = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    old = unit[names[1]]
    risks = {
        names[0]: unit[names[0]],
        names[1]: replace(
            old, influence_curve=2 * old.influence_curve, variance=4 * old.variance, node=None
        ),
    }
    stored = _gain(unit.estimates, names, 1.0)
    for d in (1.0, 2.0):
        for order in (names, names[::-1]):
            assert not _gain({**risks, "old": stored}, order, d).supplies_inference
    # The curve is the same, but the risk now carries a regret allowance or a score offset.
    from cleverly.inference.regret import RegretAllowance

    for change in (
        {"regret": RegretAllowance(0.01, 0.03, 0.4), "rule_widened": True},
        {"score_offset": 0.01},
    ):
        risks[names[1]] = replace(old, **change)
        for d in (1.0, 2.0):
            assert not _gain({**risks, "old": stored}, names, d).supplies_inference


def test_stored_pairs_that_disagree_withhold_in_either_order():
    from tests.unit.test_constant_level import _positive_pair, _transform_fit

    r = _transform_fit("rule", stratified=True)
    names = [n for n in _positive_pair(r) if "[S=" not in n]
    risks = {n: r[n] for n in names}
    corrected, plain = _gain(risks, names, 2.0), _gain(r.estimates, names, 3.0)
    assert corrected.leverage is not None and plain.leverage is None
    for stored in ((corrected, plain), (plain, corrected)):
        estimates = {**risks, **{str(j): e for j, e in enumerate(stored)}}
        for order in (names, names[::-1]):
            for d in (1.0, 30.0):
                assert not _gain(estimates, order, d).supplies_inference
        for order in (names, names[::-1]):
            for d in (2.0, 3.0):
                assert not _gain(estimates, order, d).supplies_inference
        assert _gain(estimates, names, 2.0).variance == corrected.variance
        assert _gain(estimates, names, 3.0).variance == plain.variance
    # The corrected pair alone is computed again from the risks, with its correction.
    for order in (names, names[::-1]):
        again = _gain({**risks, "pair": corrected}, order, 5.0)
        assert again.leverage is not None
        assert again.variance / 25 == pytest.approx(corrected.variance / 4, rel=1e-12)
        assert again.leverage.total_variance / 25 == pytest.approx(
            corrected.leverage.total_variance / 4, rel=1e-12
        )


def test_a_reversed_pair_shows_no_bootstrap_of_the_other_order(spaced):
    unit, _ = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    forward = _gain(unit.estimates, names, 1.0).bootstrap
    assert forward is not None and forward.ci[1] < 0
    assert _gain(unit.estimates, names[::-1], 1.0).bootstrap is None
    assert _gain(unit.estimates, names, 2.0).bootstrap is None


@pytest.mark.parametrize("d", SPACINGS)
def test_spacing_of_a_policy_contrast_with_a_skew_interval(d):
    """The policy bound already holds the squared spacing, so it is added once."""
    from tests.unit.test_correlated_contrast_interval import _pair
    from tests.unit.test_restricted_mean_estimand import _same_units

    risks = {
        key: replace(part, skew_interval=True)
        for key, part in zip("ab", _pair().components, strict=True)
    }
    for order in ("ab", "ba"):
        one, other = (_gain(risks, list(order), w) for w in (1.0, d))
        assert one._added > 0
        _same_units(one, other, d)
        assert other.small_sample_df == pytest.approx(one.small_sample_df, rel=1e-9)


def test_spacing_of_a_stored_pair_in_the_bootstrap(spaced):
    unit, at = spaced
    days = at(30.0, 8)
    for plans in (("mix", "fixed"), ("fixed", "mix")):
        one = unit.rmtl(plans[0], 2, versus=plans[1]).bootstrap
        other = days.rmtl(plans[0], 60, versus=plans[1]).bootstrap
        assert np.asarray(other.ci) == pytest.approx(30 * np.asarray(one.ci), rel=1e-11)


@pytest.mark.parametrize("d", SPACINGS)
def test_spacing_of_a_stratified_pair(d):
    """The leverage the stored marginal pair has, or lacks, carries over to another spacing."""
    from tests.unit.test_constant_level import _positive_pair, _transform_fit
    from tests.unit.test_restricted_mean_estimand import _same_units

    r = _transform_fit("rule", stratified=True)
    names = [n for n in _positive_pair(r) if "[S=" not in n]
    for order in (names, names[::-1]):
        one, other = (_gain(r.estimates, order, w) for w in (1.0, d))
        assert one._restored and one._added > 0
        _same_units(one, other, d)


@pytest.mark.parametrize("d", (*SPACINGS, 1.0, 7.0))
@pytest.mark.parametrize("folds", [1, 5])
def test_spacing_of_an_adaptive_pair(d, folds):
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    from cleverly.estimators import AdaptiveIPTW
    from cleverly.interventions import Rule, Static
    from tests.unit.test_restricted_mean_estimand import _same_units

    i = np.arange(480)
    a, s, z = i % 2, i // 4 % 2, i // 8
    y = (z % 7 < 1 + a + s) & ~((a == 1) & (s == 1))
    r = (
        AdaptiveIPTW(
            interventions=[Static(0), Rule(lambda h: h["S"], "mix", rule_kind="known")],
            estimands=["ey_regime"],
            reduced_outcome_learner=DummyClassifier(),
            cross_fit=folds > 1,
            n_folds=5,
            random_state=6137,
            simultaneous=False,
        )
        .fit(
            pd.DataFrame({"A": a, "S": s, "Y": y.astype(int)}),
            outcome="Y",
            treatment="A",
            covariates=["S"],
            treatment_probabilities={0: np.full(480, 0.5), 1: np.full(480, 0.5)},
        )
        .single()
    )
    names = list(r.estimates)[:2]
    for order in (names, names[::-1]):
        one, other = (_gain(r.estimates, order, w) for w in (1.0, d))
        assert one._adaptive_pair is not None and one._added > 0
        reverse = _gain(r.estimates, order, -d)
        assert reverse.ci == (-other.ci[1], -other.ci[0])
        assert reverse._added == other._added
        _same_units(one, other, d)


@pytest.mark.parametrize("d", (0.1, *SPACINGS))
def test_a_covered_bound_adds_nothing_at_any_spacing(d):
    """A bound that the node supplement covers exactly leaves no rounding error behind."""
    from types import SimpleNamespace

    from cleverly.inference.influence import ParameterEstimate

    for bound in np.random.default_rng(719058629).uniform(1e-4, 1e-2, 50):

        def reach(gradient, bound=bound):
            return float(bound * gradient[0] ** 2)

        x = SimpleNamespace(
            node=SimpleNamespace(
                loadings=SimpleNamespace(bound=reach),
                gradient=np.array([d]),
                node_variance=reach(np.array([d])),
            ),
            _unit=d,
            _level_loss=None,
            _several_decisions=True,
            _hidden_factor=1.0,
        )
        ParameterEstimate._apply_bound(x, bound)
        assert x._hidden <= 4e-16 * bound * d**2


@pytest.mark.parametrize("d", (365.0, 1e-6))
def test_a_pair_is_matched_in_risk_units(d):
    """The tolerance is one on risks: a large spacing does not tighten it, a small one not widen."""
    from cleverly.inference.influence import _matches_difference
    from tests.unit.test_restricted_mean_estimand import _risk_pair

    u = np.tile([1.0, -1.0, 1.0, -1.0], 10)
    v = np.tile([1.0, 1.0, -1.0, -1.0], 10)
    pair = _risk_pair(u, v, 0.4, 0.2, d)
    for shift, same in ((0.0, True), (5e-10, True), (2e-9, False)):
        moved = replace(pair, psi=pair.psi + shift * d, components=None)
        assert _matches_difference(moved, *pair.components) is same


@pytest.mark.parametrize("d", [0.5, 1.0, 2.0, 7.0])
def test_signed_level_difference(spaced, d):
    r, _ = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    for order in (names, names[::-1]):
        one = _gain(r.estimates, order, 1.0)
        forward = _gain(r.estimates, order, d)
        reverse = _gain(r.estimates, order, -d)
        assert reverse._restored and reverse._added > 0
        assert reverse.ci == tuple(-x for x in reversed(forward.ci))
        assert reverse._hidden == pytest.approx(one._hidden * d**2)
        assert reverse._added == reverse._hidden
        for w in (d, -d):
            made = r.contrast(
                lambda x, w=w: w * (x[0] - x[1]), order, gradient=lambda x, w=w: np.array([w, -w])
            )
            assert made._restored
            assert made.ci == _gain(r.estimates, order, w).ci


def test_valid_unrestored_sibling(spaced):
    r, _ = spaced
    names = ["risk_regimen[mix @ t=1]", "risk_regimen[fixed @ t=1]"]
    risks = {k: r[k] for k in names}
    plain = _gain({k: v._before_level or v for k, v in risks.items()}, names, 1.0)
    assert plain.supplies_inference and plain._level_loss is None
    assert _gain({**risks, "plain": plain}, names, 1.0)._restored


def test_hazard_difference_scale():
    from tests.unit.test_constant_level import _event_paths

    r = _event_paths()
    names = ["risk_regimen[two @ t=3]", "risk_regimen[one @ t=3]"]
    for d in (2.0, -2.0, 0.5, -7.0):
        made = r.contrast(
            lambda x, d=d: d * (x[0] - x[1]), names, gradient=lambda x, d=d: np.array([d, -d])
        )
        assert made.ci == _gain(r.estimates, names, d).ci


@pytest.mark.parametrize("d", [0.5, 1.0, 2.0, 7.0])
def test_survival_and_time_lost_are_mirrors(spaced, d):
    unit, at = spaced
    r = unit if d == 1 else at(d)
    horizon = 2 if d == 1 else 2 * d
    for a, b in (("mix", "fixed"), ("fixed", "mix")):
        loss = r.rmtl(a, horizon, versus=b)
        gain = r.rmst(a, horizon, versus=b)
        assert gain.ci == (-loss.ci[1], -loss.ci[0])
        assert gain._added == loss._added > 0


def test_transformed_pair_keeps_records_without_printing_bootstrap_cautions(spaced):
    from cleverly import _cautions as ca
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    result, _ = spaced
    names = [f"risk_regimen[{plan} @ t=1]" for plan in ("mix", "fixed")]
    risk = result[names[0]]
    mark = ca.Caution("thin_data", "few_rows", 8, 10, "arm 1")
    marked = replace(risk, cautions=(*risk.cautions, mark))
    result = replace(result, estimates={**result.estimates, names[0]: marked})
    transform = Transform.range_logit(-1, 1)

    def difference(x):
        return x[0] - x[1]

    plain = result.contrast(difference, names)
    assert plain._restored and any(c.level_outcome for c in plain.cautions)
    direct = result.contrast(difference, names, transform=transform)
    assert direct.bootstrap is not None and mark in direct.bootstrap.cautions
    for held in (direct, transform_estimate(plain, transform)):
        assert not held.supplies_inference
        assert "8 effective rows" not in " ".join(str(held.summary()).split())
        assert set(plain.cautions) <= set(held.cautions)
