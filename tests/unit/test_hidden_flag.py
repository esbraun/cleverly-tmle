"""The decision to use the hidden variance and its support record (T14)."""

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly._inference_status import FEW_DECIDING_UNITS_STATUS
from cleverly._support import Support, experimental_for
from cleverly.estimators.serialize import dumps, loads
from cleverly.inference import interval_reference
from cleverly.inference.influence import (
    carry_support,
    median_estimates,
    with_precedent_status,
)
from cleverly.inference.policy import PolicyCovariance, PolicyVariance
from cleverly.inference.results import as_reported
from cleverly.longitudinal.estimator import _refit_bound, _with_support_of
from cleverly.study import _narrow_bands, _narrow_bootstrap_band
from tests.unit.test_correlated_contrast_interval import _pair, _record

PLAIN = Support("supported", "Row test covers this configuration.")


def _two(factor):
    # Both policies randomize equally at visit two. At visit one the gaps
    # are +/- 1/2, 50 followers per level, all outcomes and residuals zero.
    from scipy.stats import norm

    part = 2 * (0.5 * (1 - 0.025 ** (1 / 50)) / norm.isf(0.025)) ** 2
    base = _pair()
    later = _record(np.arange(100) // 2 % 2, np.zeros(100), 0.5)

    def extend(arm):
        r = arm._record
        return replace(
            arm,
            _record=replace(
                r,
                population=replace(r.population, nodes=r.population.nodes + later.population.nodes),
                chances=r.chances + later.chances,
                predictions=r.predictions + later.predictions,
                residuals=r.residuals + later.residuals,
            ),
        )

    item = replace(
        base,
        components=tuple(map(extend, base.components)),
        support=PLAIN,
        variance=part / (factor**2 - 1),
    )
    assert item._hidden == pytest.approx(part, rel=1e-12)
    return item


def test_flag_limit():
    for f in (1.3, 1.3 * (1 + 5e-10)):
        e = _two(f)
        assert e._added == 0 and e.support == PLAIN
        assert "hidden_std_err" not in e.to_dict()
    e = _two(1.3 * (1 + 2e-9))
    assert e._added == e._hidden > 0
    assert e.support.label == "experimental" and e._flag and e._flag in e.support.reason
    assert e.to_dict()["hidden_std_err"] == pytest.approx(np.sqrt(e._hidden))
    assert replace(e, components=None).support == PLAIN
    assert replace(e, variance=0)._flag
    assert replace(e, inference=FEW_DECIDING_UNITS_STATUS).support == PLAIN
    other = Support("experimental", "Separate condition.")
    assert other.reason in replace(e, support=other).support.reason
    assert all(not arm._flag for arm in e.components)


def test_flag_one_decision():
    from tests.unit.test_separable_contrast_variance import _trial_records

    for f in (1.2, 1.5):
        e = _two(f)
        one = replace(e, components=_pair().components)
        assert one._added == pytest.approx(e._hidden)
        assert one.support == PLAIN
        sep = replace(
            e,
            components=tuple(
                replace(a, _record=r)
                for a, r in zip(e.components, _trial_records()[:2], strict=True)
            ),
        )
        assert sep._added == pytest.approx(7.79564959e-5)
        assert sep.support == PLAIN
    from tests.unit.test_measured_targets import _fit

    held = _fit("G63.held.cross_fitted")
    visits = [
        x
        for x in held.estimates.values()
        if x.components and len(x.components[0]._record.population.nodes) == 3
    ]
    assert visits
    for item in visits:
        assert item.components[0]._record.decisions == 1
        assert item._added == item._hidden and not item._flag


def test_supplement_preserves_curve_error():
    e = _two(1.4)
    v = e.variance / 2
    policy = PolicyVariance(PolicyCovariance(("a",), np.array([[v]])), np.ones(1), e.variance, v)
    p = replace(e, variance=v, policy=policy, covariance_rule="policy_weighted")
    assert p._added and p.variance != policy.influence_variance
    assert p.to_dict()["influence_curve_std_err"] == np.sqrt(policy.influence_variance)


def test_flag_reported_variance():
    e = _two(1.4)
    v = e._hidden / (1.2**2 - 1)
    policy = PolicyVariance(PolicyCovariance(("a",), np.array([[v]])), np.ones(1), e.variance, v)
    p = replace(e, variance=v, policy=policy, covariance_rule="policy_weighted")
    assert p._default_variance() == e.variance
    assert p._added == 0 and p.support == PLAIN
    from cleverly.inference.node_variance import NodeLoadings, NodeVariance

    extra = e._hidden / 2
    weights = np.full((100, 1, 1), np.sqrt(100 * extra))
    node = NodeVariance(
        NodeLoadings(("a",), weights, (1,), False, 100, (), decision=weights / 2),
        np.ones(1),
        e.variance,
    )
    with_node = replace(e, variance=e.variance + extra, node=node)
    assert with_node._hidden == pytest.approx(extra)
    assert not with_node._flag and not with_node._added


def test_boundary_reason_survives_removing_the_contrast_flag():
    from cleverly.inference.node_variance import NodeLoadings, NodeVariance
    from cleverly.longitudinal.estimator import _boundary_node_labels

    e = _two(2.0)
    weights = np.full((100, 1, 1), np.sqrt(100 * e._hidden / 10))
    node = NodeVariance(
        NodeLoadings(("a",), weights, (1,), False, 100, (), decision=weights / 2),
        np.ones(1),
        e.variance,
    )
    both = replace(e, variance=node.variance, node=node)
    assert both._flag and both._added > 0
    shown = _boundary_node_labels({"contrast": both})["contrast"]
    plain = replace(both, components=None)
    expected = _boundary_node_labels({"contrast": plain})["contrast"]
    assert expected.support.label == "experimental"
    assert shown._flag in shown.support.reason
    assert expected.support.reason in shown.support.reason
    assert replace(shown, components=None).support == expected.support


def test_flag_mean():
    from cleverly.interventions.learned import mean_over_splits

    high = _two(1.4)
    a, b = high.components
    same = replace(high, components=(a, replace(b, _record=a._record)))
    assert high._flag and not same._flag
    mean = mean_over_splits([{"ate": high}, {"ate": same}], variance=lambda _: high.variance)["ate"]
    assert mean._hidden == pytest.approx(high._hidden / 4)
    assert mean.support == PLAIN and mean._added == 0


def test_flag_end(monkeypatch):
    e = _two(1.4)
    other = _two(1.2)
    seen = []
    original = type(e)._plugin_std_error

    def read(item):
        seen.append(item.support)
        return original(item)

    monkeypatch.setattr(type(e), "_plugin_std_error", read)
    for start, end in ((e, other), (other, e)):
        seen.clear()
        ref = interval_reference(
            start, psi=0.01, std_error=end.variance**0.5, components=end.components
        )
        assert seen[0] == start.support
        assert ref.std_error**2 == pytest.approx(end.variance + start._added)
        assert interval_reference(start, level=0.99).std_error == start.std_error


def _median(*items):
    return median_estimates(with_precedent_status([{"ate": x} for x in items]))["ate"]


def test_flag_median():
    low, high = _two(1.2175), _two(1.347)
    assert _median(low, high).support == PLAIN
    with pytest.raises(ValueError, match="different support"):
        _median(low, replace(high, support=experimental_for(PLAIN, high._flag)))
    with pytest.raises(ValueError, match="different support"):
        _median(high, replace(high, support=experimental_for(PLAIN, "Another condition.")))
    m = _median(high, high)
    assert m._flag and m._flag != high._flag and m._flag in m.support.reason
    assert m._split_added and m.variance_source == "split_hidden_variance"
    text = " ".join(str(m.summary()).split())
    assert "some groups had no variation in the outcome" in text
    assert "Variance for unseen outcomes was added." in text
    assert m.ci == high.ci and m._added == 0
    assert m.variance == high.variance + high._added
    assert replace(m)._flag == m._flag
    # A raw factor just inside tolerance must still participate in the median.
    assert _median(_two(1.3 * (1 + 5e-10)), _two(1.3 * (1 + 1.9e-9)))._flag
    assert not _median(high, replace(high, inference=FEW_DECIDING_UNITS_STATUS))._flag
    assert not _median(high, replace(high, inference=FEW_DECIDING_UNITS_STATUS)).supplies_inference
    assert carry_support({"ate": low}, {"ate": m})["ate"].support == PLAIN
    assert as_reported(low, m).support == PLAIN
    assert as_reported(high, _median(low, high)).support == high.support


def test_flag_repeated_contrast():
    from tests.studies import canonical_hazard_time_varying_multinode as h

    d, _ = h.draw_from_seed("multinode", 2000, 73103)
    r = h.LTMLE(
        h.regimens(),
        reference=h.REFERENCE,
        n_folds=2,
        repeats=2,
        simultaneous=False,
        survival_model="hazard",
        targeting=h.ALGORITHM,
        tol=h.TOL,
        random_state=0,
        **h.learners(),
    ).fit(d, **h.law.LAW.columns())
    k = h.contrast_name("policy", 3)
    assert sum(bool(draw.estimates[k]._flag) for draw in r._repeats) == 1
    for factor in (1.2, 1.4):
        draws = tuple(
            replace(
                draw,
                estimates={
                    **draw.estimates,
                    k: replace(
                        draw.estimates[k], variance=draw.estimates[k]._hidden / (factor**2 - 1)
                    ),
                },
            )
            for draw in r._repeats
        )
        m = _median(*(draw.estimates[k] for draw in draws))
        for split in (draws, r._repeats):
            fit = replace(r, _repeats=split, estimates={**r.estimates, k: m})
            double = fit.contrast(lambda v: 2 * v[0], [k], name="double")
            assert double.psi == pytest.approx(2 * m.psi)
            assert not double._added and bool(double._flag) == bool(m._flag)
            if m._flag:
                assert (
                    double.support.label == "experimental" and double._flag in double.support.reason
                )


def test_flag_replay():
    low, high = _two(1.2), _two(1.4)
    for source, replayed in ((high, low), (low, high)):
        e = _with_support_of(replayed, source, {None: None}, few={source.name: None})
        assert e.support == replayed.support and e._added == replayed._added


def test_flag_saved_bound(monkeypatch):
    from cleverly.longitudinal.estimator import _exact_replay_equal
    from tests.studies import canonical_hazard_time_varying_multinode as h
    from tests.studies.hazard_time_varying_multinode_properties import iterated_fit

    d, _ = h.draw_from_seed("multinode", 2000, 86204)
    fit = iterated_fit("multinode", d)
    key = h.contrast_name("policy", 3)
    for result in (fit, loads(dumps(fit))):
        e = result[key]
        replay = _refit_bound(result, result.repeats[0], (0.05, 1.0)).estimates[key]
        assert e._flag and e._added and not replay._added and not replay._flag
        assert e._flag not in replay.support.reason
        back = _refit_bound(result, result.repeats[0], result.config.g_bounds).estimates[key]
        assert (back.support, back._added) == (e.support, e._added)
    saved = loads(dumps(fit))
    assert all(_exact_replay_equal(e, saved[k]) for k, e in fit.estimates.items())
    # Refit the same law at the replay's bound. Going back must add the flag.
    from functools import partial

    from tests.studies import hazard_time_varying_multinode_properties as laws

    monkeypatch.setattr(laws, "LTMLE", partial(laws.LTMLE, g_bounds=(0.05, 1.0)))
    unflagged = iterated_fit("multinode", d)
    assert unflagged[key]._hidden > 0 and not unflagged[key]._added
    loaded = loads(dumps(unflagged))
    assert all(_exact_replay_equal(e, loaded[k]) for k, e in unflagged.estimates.items())
    restored = _refit_bound(loaded, loaded.repeats[0], fit.config.g_bounds).estimates[key]
    assert restored._added == fit[key]._added and restored._flag == fit[key]._flag
    assert restored._flag in restored.support.reason


def test_flag_member_keeps_neighbor():
    from cleverly.inference.multiplier import simultaneous_bands

    high = _two(1.4)
    low = _two(1.2)
    unmarked = replace(high, components=None)
    bands = [
        simultaneous_bands({"first": first, "second": low}, random_state=4, band_scale="identity")
        for first in (high, unmarked)
    ]
    assert high._flag in bands[0].support.reason
    assert high._flag not in bands[1].support.reason
    assert bands[0].critical_value == bands[1].critical_value
    assert bands[0].bands["second"] == bands[1].bands["second"]
    assert np.ptp(bands[0].bands["first"]) > np.ptp(bands[1].bands["first"])


def _ipsi():

    from tests.unit.test_ipsi_e2e import (
        IPSI,
        LONGITUDINAL_NODES,
        TILTS,
        longitudinal_learners,
        make_longitudinal,
    )

    d, _ = make_longitudinal(n=400, seed=0)
    model = IPSI(TILTS, **longitudinal_learners(n_bootstrap=24, simultaneous=True))
    return model.fit(d.iloc[:120], outcome="Y", **LONGITUDINAL_NODES)


@pytest.mark.parametrize("mapped", [False, True])
def test_flag_unrepeated_contrast(mapped):
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    fit = _ipsi()
    key = "ate_regimen[odds x2 vs natural course]"
    source = fit[key]
    assert source._flag
    transform = Transform("double", lambda x: 2 * x, lambda x: x / 2, lambda x: 2)
    estimate = fit.contrast(lambda v: 2 * v[0], [key], transform=transform if mapped else None)
    assert estimate.psi == 2 * source.psi and not estimate._added
    assert estimate._flag and estimate._flag in estimate.support.reason
    if mapped:
        direct = transform_estimate(source, transform, cluster=None)
        assert direct._flag and direct._flag in direct.support.reason


def test_flag_bands():
    fit = _ipsi()
    keep = {k: e for k, e in fit.estimates.items() if e.components is None}
    flag = fit["ate_regimen[odds x2 vs natural course]"]._flag
    assert flag
    for band, narrow in (
        (
            fit.simultaneous,
            lambda r: _narrow_bands(
                r, keep, SimpleNamespace(runtime=SimpleNamespace(random_state=0))
            ),
        ),
        (fit.bootstrap_band, lambda r: _narrow_bootstrap_band(r, keep)),
    ):
        assert band.support.label == "experimental" and flag in band.support.reason
        subset = narrow(fit)
        assert flag not in subset.support.reason and subset.support.label == "experimental"
        clean = replace(
            fit,
            simultaneous=replace(fit.simultaneous, support=fit.simultaneous.support._ordinary),
            bootstrap_band=replace(
                fit.bootstrap_band, support=fit.bootstrap_band.support._ordinary
            ),
        )
        control = narrow(clean)
        assert subset.support == control.support
        assert subset.critical_value == control.critical_value
        assert subset.bands == control.bands


def test_flag_bare(monkeypatch):
    import cleverly.inference.influence as inf

    e = _two(1.2)
    monkeypatch.setattr(inf, "hidden_variance", lambda *_: 0.0)
    bare = replace(e)
    for f in fields(e):
        if f.name != "_hidden":
            assert getattr(e, f.name) is getattr(bare, f.name) or getattr(e, f.name) == getattr(
                bare, f.name
            )
    assert e.ci == bare.ci and e.pvalue == bare.pvalue


def test_complete_split_variance():
    from cleverly.inference.influence import LeverageCorrection, apply_leverage

    for factor, take in [(1.3, False), (1.3000000013, False), (1.300000002, True)]:
        assert bool(_two(factor)._added) == take
    low, high = _two(1.2), _two(1.5)
    for parts in [(_two(1.05), high), (low, high), (low, high, low), (high, low, high)]:
        m = _median(*parts)
        base = np.median([p.variance for p in parts])
        assert m.variance == np.median([p.variance + p._added for p in parts])
        assert m._split_added and m._bootstrap_std_error() == np.sqrt(base)
        corrected = apply_leverage(m, LeverageCorrection(20.0, 20.0, 2.0))
        assert corrected.variance == pytest.approx(base * 1.2 + m.variance - base, rel=1e-10)
        assert corrected._bootstrap_std_error() == pytest.approx(np.sqrt(base * 1.2), rel=1e-10)

    def hold(arm):
        record = arm._record
        pop = record.population
        return replace(
            arm,
            _record=replace(
                record,
                population=replace(pop, nodes=(pop.nodes[0], replace(pop.nodes[1], held=True))),
            ),
        )

    held = replace(low, components=tuple(map(hold, low.components)))
    assert held._added == low._hidden and not held._flag
    assert _median(held, held).variance == held.variance + held._added
    cancelled = _median(high, replace(high, influence_curve=-high.influence_curve))
    assert cancelled.reads_skew_t and cancelled.acceleration == 0
    assert cancelled.small_sample_df == cancelled.n - 1


def test_adaptive_prefixes():
    from scipy.stats import norm

    from cleverly.inference._hidden import AdaptivePopulation, AdaptiveRecord, adaptive_variance

    # Only the first two rows distinguish policies. A third level is skipped.
    p = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    q = np.array([[1.0, 0.0, 0.0]] * 3)
    z = norm.isf(0.025)
    for reverse in (False, True):
        y = np.array([0.0, 1.0, 0.0])
        if reverse:
            y = 1 - y
        raw = np.ones_like(p) * 0.5
        pop = AdaptivePopulation(np.arange(3), np.ones(3), np.array([1, 1, 0]), y, raw)
        a = AdaptiveRecord(pop, p, raw.copy(), np.zeros_like(p), np.zeros_like(p))
        b = replace(a, chances=q)

        def check(part, a=a, b=b):
            expected = (2 / 3 / z) ** 2 + (part / 3 / z) ** 2
            for x, u in [(a, b), (b, a)]:
                assert adaptive_variance(x, u, 0.05) == pytest.approx(
                    expected, rel=1e-10, abs=1e-13
                )

        check(0.0)
        a.prediction[1, 1] = -1e-11 if reverse else 1e-11
        check(0.0)
        a.prediction[:2, 1] = [9e-9, 1e-9] if reverse else [1e-9, 9e-9]
        check(0.975)
        a.prediction[:] = 0.0
        a.effective[0, 1] = 0.2
        check(0.975)
        a.effective[0, 1] = 0.5
        raw[0, 1] = 0.0
        check(0.975)
        assert adaptive_variance(a, a, 0.05) is None
        assert adaptive_variance(a, replace(b, population=replace(pop)), 0.05) is None
        raw[0, 1] = 0.5
        y[1] = y[0]
        check(2 * (1 - np.sqrt(0.025)))


def test_adaptive_weighted_credit():
    from scipy.stats import norm

    from cleverly.inference._hidden import AdaptivePopulation, AdaptiveRecord, adaptive_variance

    # Rows 0 and 1 follow different policies. The others share one, so their loads never count.
    w = np.array([2.0, 3.0, 5.0, 1.0])
    half = np.full((4, 2), 0.5)
    pop = AdaptivePopulation(np.arange(4), w, np.array([1, 1, 0, 1]), np.zeros(4), half)
    p = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    q = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    z = norm.isf(0.025)
    unfollowed = (5 / 11 / z) ** 2
    followed = (5 * (1 - np.sqrt(0.025)) / 11 / z) ** 2
    for load, credit in [((0.25, -0.5), (0.5**2 + 1.5**2) / 11**2), ((2.0, 2.0), np.inf)]:
        one = np.array([[0.0, load[0]], [0.0, load[1]], [9.0, 0.0], [0.0, 9.0]])
        a = AdaptiveRecord(pop, p, half, np.zeros((4, 2)), one)
        b = AdaptiveRecord(pop, q, half, np.zeros((4, 2)), np.zeros((4, 2)))
        for x, u in [(a, b), (b, a)]:
            assert adaptive_variance(x, u, 0.05) == pytest.approx(
                unfollowed + max(0.0, followed - credit), rel=1e-10, abs=1e-13
            )


def test_split_triples_and_routes(monkeypatch):
    import cleverly.inference.influence as inf
    from cleverly.inference.results import estimate_covariance, median_covariance

    for v, t, expected in [
        ([1, 1, 1], [0, 0, 99], 1),
        ([0, 0, 1], [1, 2, 0], 1),
        ([1, 4, 9], [8, 0, 0], 9),
    ]:
        parts = []
        for base, extra in zip(v, t, strict=True):
            monkeypatch.setattr(inf, "hidden_variance", lambda *_, x=extra: x)
            parts.append(replace(_pair(), variance=base, support=PLAIN))
        draws = [{"ate": p} for p in parts]
        assert _median(*parts).variance == expected
        assert median_covariance(draws, ["ate"])[0, 0] == expected
    mover = replace(_pair(shared=False), support=PLAIN)
    monkeypatch.setattr(inf, "implied_correlation", lambda *_: 0.3)
    assert mover._mover_arms() and not _median(parts[0], mover, parts[1]).reads_skew_t
    e = parts[0]
    arm = e.components[0]
    joint = estimate_covariance({"x": e, "y": arm}, ["x", "y"])
    plain = estimate_covariance({"x": replace(e, components=None), "y": arm}, ["x", "y"])
    np.testing.assert_allclose(joint - plain, np.diag([e._added, 0]), atol=1e-13, rtol=1e-10)
