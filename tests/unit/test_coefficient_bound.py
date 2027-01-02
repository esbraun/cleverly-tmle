"""Nonzero coefficient scores under cumulative clipping."""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from cleverly.estimators.serialize import dumps, loads
from cleverly.inference.influence import (
    bound_hides,
    make_estimate,
    median_estimates,
    omission_reach,
    omitted_ratio,
)
from cleverly.longitudinal import LTMLE, SDR, BlipProjection, blip
from cleverly.longitudinal._omission import _clear, _size
from cleverly.longitudinal._prefix import prefix_omission
from cleverly.longitudinal.estimator import _fitted_replay_matches, _refit_bound
from cleverly.msm import MSM

a0, sh = -0.15, 0.8


class _M(BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.classes_ = np.array([0, 1])
        u, i = np.unique(X.round(9), axis=0, return_inverse=True)
        i = i.ravel()
        self.t_ = dict(zip(map(tuple, u), np.bincount(i, w * y) / np.bincount(i, w), strict=True))
        self.g_ = np.average(y, weights=w)
        return self

    def _m(self, X):
        u, i = np.unique(np.asarray(X, float).round(9), axis=0, return_inverse=True)
        return np.array([self.t_.get(tuple(r), self.g_) for r in u])[i.ravel()]


class R(RegressorMixin, _M):
    def predict(self, X):
        return self._m(X)


class C(ClassifierMixin, _M):
    def predict_proba(self, X):
        p = self._m(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self._m(X) > 0.5).astype(int)


P = {"never": (0, 0), "always": (1, 1)}


def pl(W, A1):
    return expit(-0.2 + 0.6 * W + 0.8 * A1)


def py(S, W, A1, L, A2):
    return expit(-0.5 + 0.7 * W + 0.4 * A1 + 0.5 * A2 + 0.6 * L + 0.3 * S)


def law(n, g):
    S = (g.random(n) < 0.2).astype(int)
    W = g.integers(-1, 2, n)
    a = a0 + sh * S + 0.6 * W
    A1 = (g.random(n) < expit(a)).astype(int)
    L = (g.random(n) < pl(W, A1)).astype(int)
    A2 = (g.random(n) < expit(a + 0.6 * L)).astype(int)
    return pd.DataFrame(
        {
            "S": S,
            "W": W,
            "A1": A1,
            "L2": L,
            "A2": A2,
            "Y": (g.random(n) < py(S, W, A1, L, A2)).astype(int),
        }
    )


def design(label, h, w):
    return np.column_stack([np.ones(len(w)), np.full(len(w), float(str(label) == "always"))])


def weighted(engine, folds, project=True, bound=0.12, clusters=60, **extra):
    rng = np.random.default_rng(83)
    d = law(6000, rng)
    d["w"] = rng.uniform(0.3, 1.7, len(d))
    d.loc[::17, "w"] = 0
    d["id"] = np.arange(len(d)) % clusters
    opts = {
        "outcome_learner": C(),
        "treatment_learner": C(),
        "pseudo_learner": R(),
        "n_folds": folds,
        "simultaneous": False,
        "g_bounds": (bound, 1.0),
        "random_state": 1,
    }
    kw = {
        "treatment": ["A1", "A2"],
        "baseline": ["S", "W"],
        "time_varying": [[], ["L2"]],
        "outcome": "Y",
        "weights": "w",
        "id": "id",
    }
    model = (
        {"msm": MSM(design=design, terms=("1", "diff"), design_kind="known"), "reference": None}
        if project
        else {"reference": "never"}
    )
    return engine(P, **model, **(opts | extra)).fit(d, **kw)


def replay(fit):
    for draw in fit._repeats:
        same = _refit_bound(fit, draw, fit.config.g_bounds)
        assert _fitted_replay_matches(fit, draw, same)
        for name, item in draw.estimates.items():
            assert same.estimates[name].bound_ratio == item.bound_ratio
            assert same.estimates[name].omission_reach == item.omission_reach
        _refit_bound(fit, draw, (1e-6, 1.0))


@pytest.mark.parametrize(
    "engine,folds,expected", [(LTMLE, 1, 0.881492), (LTMLE, 2, 0.792523), (SDR, 2, 0.793743)]
)
def test_weighted(engine, folds, expected):
    f = weighted(engine, folds)
    e = f["msm_regimen[diff]"]
    assert e.bound_ratio == pytest.approx(expected, abs=1e-5)
    m = f.msm_fits[0]
    a, b = m.fits
    np.testing.assert_allclose(
        e.first_order_curve,
        b.influence_curve_scaled - a.influence_curve_scaled,
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        e.omitted_curve, b.omitted_curve_scaled - a.omitted_curve_scaled, rtol=1e-9, atol=1e-11
    )
    np.testing.assert_array_equal(e.omission_centring, f.data.weights)
    assert e.inference == "truncated_cumulative_plugin"
    assert e.reference_df is e.deciding_df is None
    replay(f)


def test_cluster():
    rng = np.random.default_rng(338)
    w = np.repeat([0.0, 1.0, 2.0, 0.5, 1.5], 8)
    cluster = np.repeat(np.arange(5), 8)
    for _ in range(138):
        d = rng.normal(size=len(w)) * w
        o = rng.normal(size=len(w)) * w * 0.35
    assert omitted_ratio(d, o, cluster, w) == pytest.approx(0.894629, abs=1e-6)
    assert omission_reach(1, d, cluster, w) == pytest.approx(10.63235, abs=1e-5)
    assert omitted_ratio(d, o, cluster) == pytest.approx(1.127341, abs=1e-6)
    assert omitted_ratio(d, o) == pytest.approx(0.972312, abs=1e-6)
    assert o.mean() != 0
    assert [bound_hides(r, h) for r in (0.949999, 0.95) for h in (0.649999, 0.65)] == [
        False,
        True,
        False,
        False,
    ]
    assert omission_reach(1, np.zeros(4)) == np.inf
    assert omission_reach(0, np.zeros(4)) == 0


def test_sizes():
    np.testing.assert_array_equal(_clear(np.array([1.0, 1e-12, -1e-6])), [1.0, 0.0, -1e-6])
    raw = np.array([0.0, 1e-8, 0.39, 0.8])
    b = np.maximum(0.4, raw)
    for i, expected in enumerate(
        (1, np.sqrt((4e7 - 1) / (4e7 - 1 + 0.4 / 0.39 - 1)), np.sqrt(1 / 3), 0.5)
    ):
        assert _size(np.eye(4)[i], np.ones(4), np.ones(4, bool), raw, b) == pytest.approx(
            expected, abs=1e-11, rel=1e-9
        )


def censored(c=-1, b=None, bound=0.35, n=12000, normal=None):
    g = np.random.default_rng([3389, 0])
    from cleverly.learners import GLM

    W = g.integers(-1, 2, n) if not normal else g.normal(size=n)
    if normal:
        S = (g.random(n) < 0.3).astype(int)
    A1 = (g.random(n) < 0.5).astype(int)
    C1 = (g.random(n) < expit(c if normal == "K" else c + (1.2 if normal else 1) * W)).astype(float)
    L = (g.random(n) < pl(W, A1)).astype(float)
    A2 = (g.random(n) < (0.5 if b is None else expit(b + 0.8 * W))).astype(int)
    logit = (
        -0.5
        + 0.4 * A1
        + 0.5 * A2
        + 0.6 * L
        + (0.7 * W + 0.8 * A2 * W if normal else 0.5 * W + 0.6 * A2 * W)
    )
    Y = (g.random(n) < expit(logit + (0.8 * (A2 - 0.5) * W * W if normal == "Q" else 0))).astype(
        float
    )
    m = C1 == 0
    d = pd.DataFrame(
        {
            "W": W,
            "A1": A1,
            "C1": C1,
            "L2": np.where(m, np.nan, L),
            "A2": np.where(m, np.nan, A2),
            "C2": np.where(m, np.nan, 1.0),
            "Y": np.where(m, np.nan, Y),
        }
    )
    if normal:
        d["S"] = S
    return BlipProjection(
        features={2: ["W"]},
        g_bounds=(bound, 1.0),
        n_folds=2,
        outcome_learner=GLM() if normal else C(),
        pseudo_learner=GLM() if normal else R(),
        treatment_learner=GLM() if normal else C(),
        simultaneous=False,
        random_state=1,
    ).fit(
        d,
        outcome="Y",
        treatment=["A1", "A2"],
        censoring=["C1", "C2"],
        baseline=["W", "S"] if normal else ["W"],
        time_varying=[[], ["L2"]],
    )


@pytest.mark.parametrize("c,b", [(1.5, -1), (-1, None)])
def test_retention(c, b):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = censored(c, b)
    inner = f._node_fits[f._node(2)]
    table = f.blip(2)
    expected = (
        (0.6136554270617183, 14.897846945250516)
        if b is not None
        else (0.49567062705703, 28.777440751230355)
    )
    last = f[table["name"].iloc[-1]]
    np.testing.assert_allclose(
        [last.bound_ratio, last.omission_reach], expected, rtol=1e-9, atol=1e-11
    )
    assert table[["std_error", "ci_lower", "ci_upper"]].isna().all().all()
    assert inner.estimates[next(iter(inner.estimates))].supplies_inference
    assert all(v.reference_df is v.deciding_df is None for v in f.estimates.values())
    check_inner(f, inner)
    if b is None:
        assert any("retention clipped" in str(w.message) for w in caught)
    replay(inner)
    refusal = f.diagnostics.capability("refute").refusal
    assert refusal is not None and refusal.roadmap == "X82"
    series = f.diagnostics.truncation_curve([0.35, 0.05]).to_frame()
    assert "truncated_cumulative_plugin" in series.to_numpy()
    restored = loads(dumps(f))
    for name, item in f.items():
        np.testing.assert_array_equal(restored[name].first_order_curve, item.first_order_curve)
        assert restored[name].support == item.support


def test_no_unit_of_a_feature_moves_the_rule(monkeypatch):
    """The prefix's part of a coefficient mixes terms whose sizes differ by the feature's unit."""

    def readings():
        f = censored(n=4000)
        table = {**f.estimates, **f._node_fits[f._node(2)].estimates}
        return {k: (e.bound_ratio, e.omission_reach, e.inference) for k, e in table.items()}

    want, phi = readings(), blip._phi
    assert any(status == "truncated_cumulative_plugin" for *_, status in want.values())
    for unit in (1e-12, 1e-6, 1e6, 1e12):

        def recode(*args, unit=unit):
            x = phi(*args)
            return x * np.array([1.0, unit])[: x.shape[1]]

        monkeypatch.setattr(blip, "_phi", recode)
        for name, (ratio, reach, status) in readings().items():
            assert (ratio, reach) == pytest.approx(want[name][:2], rel=1e-6)
            assert status == want[name][2]


def test_three_increments():
    # Death at two on row one. Row two is censored at three.
    w = np.array([1.0, 2.0, 1.0, 0.0])
    data = SimpleNamespace(
        n=4,
        weights=w,
        uncensored_through=lambda t: np.array([1, 1, t < 3, 1], bool),
        event_free_through=lambda t: np.array([1, t < 2, 1, 1], bool),
    )
    factors = np.tile([0.8, 0.4, 0.5], (4, 1))
    retention = SimpleNamespace(
        factors=factors, through=lambda t: np.full(4, [1, 0.8, 0.4, 0.4][t])
    )
    values = [np.tile([z, 30 * z], (4, 1)) for z in (1.0, 2.0, 5.0, 9.0)]
    stage = SimpleNamespace(
        time=4, constant=np.array([False, True]), targeted=values[:3], target=values[3]
    )
    o, e = prefix_omission(data, stage, retention, np.ones(2), 7.0)
    np.testing.assert_allclose(
        o, [0.625 * 3 + 3.75 * 4, -2 * 0.625 * 2, 0.625 * 3, 0.0], rtol=1e-9, atol=1e-11
    )
    assert e == pytest.approx(0.25 * (np.sqrt(6.5) + 4 + 7) + 0.75 * (4 + 7), abs=1e-11, rel=1e-9)
    factors[0, -1] = 0
    assert np.isinf(prefix_omission(data, stage, retention, np.ones(2), 7.0)[0][0])


def test_combination():
    from cleverly.inference.results import smooth_contrast

    x = np.array([-1.0, -1, 1, 1]) * np.sqrt(0.75)
    y = np.array([-1.0, 1, -1, 1]) * np.sqrt(0.75)
    items = {}
    for name, sign in (("a", 1), ("b", -1)):
        d = x + sign * 0.01 * y
        o = sign * 0.01 * y
        items[name] = make_estimate(
            name,
            1.0,
            x + sign * 0.2 * y,
            n=4,
            rule_widened=False,
            first_order_curve=d,
            omitted_curve=o,
            omission_error=0.01,
            bound_ratio=omitted_ratio(d, o),
            omission_reach=omission_reach(0.01, d),
        )
    diff = smooth_contrast(
        items, lambda v: v[0] - v[1], ["a", "b"], n=4, gradient=lambda v: np.array([1.0, -1.0])
    )
    assert diff.bound_ratio == pytest.approx(0.5)
    assert diff.omission_reach == pytest.approx(2.0)
    assert diff.inference == "truncated_cumulative_plugin"
    from cleverly.inference.results import Transform, transform_estimate

    ratio = smooth_contrast(
        items,
        lambda v: v[0] / v[1],
        ["a", "b"],
        n=4,
        scale="ratio",
        gradient=lambda v: np.array([1.0, -1.0]),
    )
    assert ratio.inference == diff.inference
    assert ratio.bound_ratio == diff.bound_ratio
    transformed = transform_estimate(replace(items["a"], psi=2.0), Transform.log())
    assert transformed.omission_error == 0.005
    assert transformed.bound_ratio == items["a"].bound_ratio
    np.testing.assert_array_equal(transformed.first_order_curve, items["a"].first_order_curve / 2)
    np.testing.assert_array_equal(transformed.omitted_curve, items["a"].omitted_curve / 2)
    items["b"] = replace(items["b"], omission_error=np.inf, omitted_curve=np.full(4, np.inf))

    def first():
        return smooth_contrast(
            items, lambda v: v[0], ["a", "b"], n=4, gradient=lambda v: np.array([1.0, 0.0])
        )

    assert first().omission_error == 0.01
    items["b"] = replace(items["b"], inference=diff.inference)
    assert not first().supplies_inference
    parts = [
        {
            "a": replace(
                items["a"], psi=float(i), first_order_curve=i * x, bound_ratio=r, omission_reach=h
            )
        }
        for i, (r, h) in enumerate(((0.91, 0.2), (0.94, 0.8), (1.0, 1.0)))
    ]
    for draws in (parts, parts[:2]):
        selected = median_estimates(draws)["a"]
        assert (selected.bound_ratio, selected.omission_reach) == (0.94, 0.8)
        np.testing.assert_array_equal(selected.first_order_curve, x if len(draws) == 3 else x / 2)


def check_inner(f, inner):
    from cleverly.longitudinal.msm import cell_terms

    m = inner.msm_fits[0]
    x = m.model.design
    a = m.model.weighted_design
    q, u = cell_terms(inner.data, [c.steps for c in m.fits], inner.scaler)
    z = q - m.model.fitted(m.beta)
    rows = f.data.uncensored_through(1)
    r = f.retention.cumulative[rows, 0] / f.retention.factors[rows, 0]
    w = inner.data.weights
    j = np.einsum("i,icp,icq->pq", w * r, a, x) / len(r)
    loads = (a @ np.linalg.inv(j).T) * r[:, None, None]
    o = np.zeros_like(q)
    for i, c in enumerate(m.fits):
        for step in c.steps:
            t = step.time - 1
            o[:, i] += (
                step.clever
                * (c.cumulative[:, t] / c.cumulative_unbounded[:, t] - 1)
                * (step.pseudo_outcome - step.targeted)
            )
    full = np.einsum("i,icp,ic->ip", w, loads, z + u + o)
    for k, e in enumerate(inner.estimates.values()):
        np.testing.assert_allclose(
            e.first_order_curve + (0 if e.omitted_curve is None else e.omitted_curve),
            full[:, k],
            atol=1e-11,
            rtol=1e-9,
        )
    stage = f.prefix_fits[1]
    gram = stage.means[[2, 3, 3, 4]].reshape(2, 2)
    beta = np.linalg.solve(gram, stage.means[:2])
    residual = (stage.target - stage.targeted[0])[rows]
    residual[:, stage.constant] = 0
    pre = residual[:, :2] - residual[:, [2, 3, 3, 4]].reshape(-1, 2, 2) @ beta
    phi = x[:, 0, :2]
    extra = (r - 1)[:, None] * pre + phi * (
        (r - 1) * (u[:, 1] - u[:, 0]) + r * (o[:, 1] - o[:, 0])
    )[:, None]
    expected = np.linalg.solve(gram, extra.T).T / f.retention.cumulative[rows, 0, None]
    for k, name in enumerate(f.blip(2)["name"]):
        np.testing.assert_allclose(
            f[name].omitted_curve[rows], expected[:, k], atol=1e-11, rtol=1e-9
        )


@pytest.mark.parametrize("multiple", [True, False])
def test_hazard_replay(multiple):
    from cleverly.longitudinal._omission import omission_error
    from tests.unit.test_hazard_msm import COMPETING, LAW, _fit, _msm

    f = _fit(COMPETING if multiple else LAW, _msm(weighted=True))
    replay(f)
    changed = _refit_bound(f, f._repeats[0], (0.4, 1.0))
    plans = {plan.label: plan for plan in f._repeats[0].replay_recipe.plans}
    offset = 0
    for m in changed.msm_fits:
        loads = m.model.weighted_design @ np.linalg.inv(m.projection.jacobian).T
        for k, e in enumerate(list(changed.estimates.values())[offset : offset + len(m.beta)]):
            expected = sum(
                loads[:, i, k] * c.omitted_curve_scaled
                for i, c in enumerate(m.fits)
                if c.omitted_curve_scaled is not None
            )
            np.testing.assert_allclose(e.omitted_curve, expected, rtol=1e-9, atol=1e-11)
            # A hazard cell takes its clipped mass from the mechanism at the bound asked for.
            error = sum(
                omission_error(
                    f.data,
                    c,
                    plans[c.regimen.label],
                    f._repeats[0].mechanism,
                    (0.4, 1.0),
                    masses=f.data.weights * abs(loads[:, i, k]),
                )
                for i, c in enumerate(m.fits)
            )
            assert e.omission_error == pytest.approx(error * f.scaler.range, rel=1e-9)
        offset += len(m.beta)
    assert offset == len(changed.estimates)


def test_repeated():
    f = weighted(LTMLE, 2, repeats=3)
    replay(f)
    for e in f.estimates.values():
        assert not e.supplies_inference


@pytest.mark.parametrize("clusters", [39, 40])
def test_floor_order(clusters):
    from cleverly.longitudinal.estimator import _coefficient_status, _Omission

    f = weighted(LTMLE, 1, clusters=clusters)
    e = f["msm_regimen[diff]"]
    assert e.inference == "truncated_cumulative_plugin"
    for status in (
        "few_cluster_plugin",
        "few_deciding_units_plugin",
        "constant_node_plugin",
        "separated_score_plugin",
        "sparse_arm_plugin",
        "unseen_history_plugin",
        "trimmed_ratio_plugin",
        "working_mechanism_plugin",
        "generated_design_plugin",
        "estimated_mechanism_plugin",
    ):
        hit = _Omission(None, 0.94, 0.1, 0.65)
        assert _coefficient_status(status, e.first_order_curve, hit, e.name, f.data) == (
            status
            if status
            in (
                "unseen_history_plugin",
                "trimmed_ratio_plugin",
                "working_mechanism_plugin",
                "generated_design_plugin",
                "estimated_mechanism_plugin",
            )
            else e.inference
        )
        assert (
            _coefficient_status(
                status, e.first_order_curve, hit._replace(bound_ratio=0.95), e.name, f.data
            )
            == status
        )


def strat(label, h, w):
    s = np.asarray(w.S, float)
    t = float(str(label) == "always")
    return np.column_stack([1 - s, s, t * (1 - s), t * s])


def mixed():
    d = law(16000, np.random.default_rng([3389, 0]))
    return LTMLE(
        P,
        reference=None,
        msm=MSM(design=strat, terms=("S0", "S1", "always:S0", "always:S1"), design_kind="known"),
        n_folds=1,
        g_bounds=(0.08, 1.0),
        outcome_learner=C(),
        pseudo_learner=R(),
        treatment_learner=C(),
        simultaneous=True,
        random_state=1,
    ).fit(d, treatment=["A1", "A2"], baseline=["S", "W"], time_varying=[[], ["L2"]], outcome="Y")


def test_family():
    from matplotlib import pyplot

    from cleverly import plotting
    from cleverly.exceptions import CapabilityError
    from cleverly.inference.multiplier import simultaneous_bands

    f = mixed()
    shown = {k for k, v in f.estimates.items() if v.supplies_inference}
    assert shown == {"msm_regimen[S0]", "msm_regimen[always:S0]"}
    assert set(f.simultaneous.bands) == shown
    with pytest.raises(CapabilityError):
        simultaneous_bands(f.estimates)
    assert f.summary() is not None
    frame = f.to_frame()
    assert frame.std_err.isna().sum() == 2
    from cleverly.plotting import _core
    from tests.unit.test_projection_deciding_outputs import _drawn

    fig = plotting.forest(f)
    assert _drawn(fig, _core.GID_INTERVAL) == 2
    assert _drawn(fig, _core.GID_POINT) == 4
    pyplot.close(fig)
    replay(f)


def test_policy_mass():
    from cleverly.longitudinal._omission import omission_error

    n = 3
    data = SimpleNamespace(
        n=n,
        weights=np.ones(n),
        censoring_names=["C"],
        node_kind=lambda t: "categorical",
        at_risk=lambda a, t: np.ones(n, bool),
    )
    treatment = np.tile([0.6, 0.4], (n, 1))
    mechanism = SimpleNamespace(
        ratio_trims={},
        treatment_observed=[treatment] * 2,
        retention_by_arm=[np.tile([0.5, 1.0], (n, 1))] * 2,
    )
    plan = SimpleNamespace(
        label="x",
        fold_average=False,
        is_mtp_node=lambda t: False,
        has_tilt=False,
        is_tilt_node=lambda t: False,
        is_policy_node=lambda t: True,
        policy_at=lambda t: np.tile([0.75, 0.25], (n, 1)),
        cumulative_numerator=lambda d: np.full((n, 2), 0.25),
    )
    raw = np.tile([0.4, 0.16], (n, 1))
    steps = [
        SimpleNamespace(
            time=i,
            clever=np.ones(n),
            trained_on=np.array([True, True, False]),
            pseudo_outcome=np.full(n, float(i)),
            targeted=np.zeros(n),
        )
        for i in (1, 2)
    ]
    cell = SimpleNamespace(
        at_risk_levels=(),
        hazard=None,
        ratio_trim=None,
        assignment=np.zeros_like(raw),
        cumulative_unbounded=raw,
        cumulative=np.maximum(0.4, raw),
        steps=steps,
        horizon=2,
    )

    def error():
        return omission_error(
            data, cell, plan, mechanism, (0.4, 1.0), masses=np.array([1.0, 1.0, 4.0]), denominator=8
        )

    assert error() == pytest.approx(
        6 / 8 * (0.75 * 0.25 * 3 + 0.25 / 0.4 * (0.75 * 0.7 + 0.25 * 0.6) * 2)
    )
    mechanism.retention_by_arm = [np.ones((n, 2))] * 2
    assert np.isinf(omission_error(data, cell, plan, mechanism, (0.1, 0.5)))
    data.node_kind = lambda t: "continuous"
    assert np.isinf(error())
    data.node_kind = lambda t: "categorical"
    mechanism.retention_by_arm = []
    assert np.isinf(error())
    cell.ratio_trim = 0.1
    assert np.isinf(error())
    assert omission_error(data, cell, None, mechanism, (0.4, 1.0), masses=np.zeros(n)) == 0


def test_inner_rotation():
    from cleverly.longitudinal._omission import _projection_omission

    w = np.array([0.0, 1.0, 2.0, 1.0])
    data = SimpleNamespace(n=4, weights=w, at_risk=lambda a, t: np.ones(4, bool))
    mech = SimpleNamespace(ratio_trims={})
    plan = SimpleNamespace(
        label="x",
        fold_average=False,
        is_mtp_node=lambda t: False,
        has_tilt=False,
        is_tilt_node=lambda t: False,
        is_policy_node=lambda t: False,
        cumulative_numerator=lambda d: None,
    )
    raw = np.array([0.0, 0.1, 0.4, 0.4])
    bounded = np.full(4, 0.4)
    step = SimpleNamespace(
        time=1,
        trained_on=np.ones(4, bool),
        clever=1 / bounded,
        pseudo_outcome=np.array([0.0, 0.5, 0.25, 0.1]),
        targeted=np.zeros(4),
    )
    cell = SimpleNamespace(
        regimen=plan,
        at_risk_levels=(),
        hazard=None,
        ratio_trim=None,
        assignment=raw[:, None],
        cumulative_unbounded=raw[:, None],
        cumulative=bounded[:, None],
        steps=[step],
        horizon=1,
        omitted_curve_scaled=np.array([0.0, 3.75, 0.0, 0.0]),
    )
    x = np.ones((4, 1, 1))
    a = np.array([2.0, 1.0, 3.0, 1.0])[:, None, None]
    baseline = np.array([1.0, 2.0, -1.0, 2.0])
    u = step.pseudo_outcome * 5
    d = w * a[:, 0, 0] / 2 * (baseline + u)

    def compute(raw_prefix):
        return _projection_omission(
            data,
            [cell],
            {"x": plan},
            mech,
            (0.4, 1.0),
            x,
            a,
            np.array([[2.0]]),
            0,
            2.0,
            d,
            (np.array(raw_prefix, dtype=float), np.ones(4)),
            baseline[:, None],
            u[:, None],
        )

    o, error = compute([0, 0.5, 1, 1])
    restored = np.array([0.0, 2.0, 6.0, 1.0]) * 4 / 9
    delta = abs(restored - [0.0, 0.5, 3.0, 0.5])
    np.testing.assert_allclose(
        d + o, restored * (baseline + u + [0.0, 7.5, 0.0, 0.0]), rtol=1e-9, atol=1e-11
    )
    assert error == pytest.approx(0.5 * 0.75 / 4 + np.mean(delta * abs(baseline)) + delta.mean())
    o, error = compute([0, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(o, [0.0, 3.75, 0.0, 0.0])
    assert error == pytest.approx(0.5 * 0.75 / 4)
    o, error = compute([0, 0, 1, 1])
    assert o[1] == error == np.inf
    from unittest.mock import patch

    from cleverly.longitudinal import _omission

    original = _omission._loadings

    def singular(matrix, *args):
        if matrix[0, 0] != 2:
            raise np.linalg.LinAlgError
        return original(matrix, *args)

    with patch.object(_omission, "_loadings", singular):
        bad, error = compute([0, 0.5, 1, 1])
        assert np.isinf(bad).all() and np.isinf(error)
    np.testing.assert_array_equal(d, w * a[:, 0, 0] / 2 * (baseline + u))


@pytest.mark.parametrize("law_name", ["Q", "K"])
def test_normal_prefix(law_name):
    f = (
        censored(0.3, None, 0.30, 8000, "Q")
        if law_name == "Q"
        else censored(-0.85, None, 0.45, 4000, "K")
    )
    inner = f._node_fits[f._node(2)]
    check_inner(f, inner)
    assert inner._node_inference == "influence_curve"
    assert all(item.support.row is None for item in inner.estimates.values())
    assert all(
        item.support.label == "experimental"
        and item.support != next(iter(inner.estimates.values())).support
        for item in f.estimates.values()
    )
    assert f[f.blip(2)["name"].iloc[-1]].inference == "truncated_cumulative_plugin"


@pytest.mark.parametrize("link", ["log", "logit", "identity"])
def test_partial(link):
    from cleverly.longitudinal.msm import cell_terms

    rng = np.random.default_rng(31)
    frame = law(3000, rng)
    shifted = link == "identity"
    if shifted:
        frame["Y"] = 7.0 + 3 * frame.Y + rng.normal(size=len(frame))
    plans = {"never": (0, 0), "first": (1, 0), "always": (1, 1)}

    def dose(label, h, w):
        return np.column_stack([np.ones(len(w)), np.full(len(w), sum(plans[label]))])

    def mass(label, h, w):
        return 1.0 + np.asarray(w.W) * 0.2 + sum(plans[label])

    model = MSM(
        design=dose,
        terms=("one", "dose"),
        link=link,
        design_kind="known",
        weights=mass,
        weights_kind="known",
    )
    f = LTMLE(
        plans,
        reference=None,
        msm=model,
        g_bounds=(0.18, 1.0),
        n_folds=1,
        random_state=10,
        simultaneous=False,
        outcome_learner=R() if shifted else C(),
        pseudo_learner=R(),
        treatment_learner=C(),
    ).fit(
        frame, treatment=["A1", "A2"], baseline=["S", "W"], time_varying=[[], ["L2"]], outcome="Y"
    )
    m = f.msm_fits[0]
    x = m.model.design
    eta = x @ m.beta
    fitted = {"log": np.exp(eta), "logit": expit(eta), "identity": eta}[link]
    derivative = {"log": fitted, "logit": fitted * (1 - fitted), "identity": np.ones_like(eta)}[
        link
    ]
    a = x * m.model.weights[:, :, None]
    j = np.einsum("icp,icq,ic->pq", a, x, derivative) / len(frame)
    inverse = np.linalg.inv(j)
    # Vary one history's score, solving the perturbed nonlinear equation.
    # Within each cell the design rows are identical, only their masses differ.
    basis = x[0]
    weights = m.model.weights.mean(axis=0)

    def perturb(cell, amount):
        beta = m.beta.copy()
        for _ in range(5):
            theta = basis @ beta
            mu = {"log": np.exp(theta), "logit": expit(theta), "identity": theta}[link]
            slope = {"log": mu, "logit": mu * (1 - mu), "identity": np.ones_like(theta)}[link]
            equation = basis.T @ (weights * (mu - fitted[0])) - amount * a[0, cell]
            beta -= np.linalg.solve(basis.T @ ((weights * slope)[:, None] * basis), equation)
        return beta

    eps = 1e-4
    for cell in range(len(m.fits)):

        def central(h, cell=cell):
            return (perturb(cell, h) - perturb(cell, -h)) / (2 * h)

        numerical = (4 * central(eps / 2) - central(eps)) / 3
        np.testing.assert_allclose(numerical, inverse @ a[0, cell], atol=1e-11, rtol=1e-9)
    q, u = cell_terms(f.data, [c.steps for c in m.fits], f.scaler)
    o = np.zeros_like(q)
    for c, cell in enumerate(m.fits):
        for step in cell.steps:
            t = step.time - 1
            rows = step.trained_on
            r = cell.cumulative[rows, t] / cell.cumulative_unbounded[rows, t]
            o[rows, c] += (
                f.scaler.range
                * step.clever[rows]
                * (r - 1)
                * (step.pseudo_outcome - step.targeted)[rows]
            )
    d = np.einsum("icp,ic->ip", a, q + u - fitted) @ inverse.T
    extra = np.einsum("icp,ic->ip", a, o) @ inverse.T
    for k, item in enumerate(f.estimates.values()):
        np.testing.assert_allclose(item.first_order_curve, d[:, k], atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(item.omitted_curve, extra[:, k], atol=1e-11, rtol=1e-9)
        from tests.studies.msm_cumulative_bound import _cell, _check

        loading = a @ inverse[k]
        error = sum(
            _cell(f, cell, abs(loading[:, i]), len(frame))[1] for i, cell in enumerate(m.fits)
        )
        _check(item, d[:, k], extra[:, k], error)


def test_ordinary_auto():
    from cleverly.learners import GLM

    rng = np.random.default_rng([338, 9, 2])
    n = 4000
    w = rng.normal(size=n)
    a = (rng.random(n) < expit(-0.9 + 0.6 * w)).astype(int)
    l = (rng.random(n) < expit(-0.2 + 0.6 * w + 0.8 * a)).astype(int)
    b = (rng.random(n) < expit(-0.9 + 0.6 * w + 0.6 * l)).astype(int)
    y = (rng.random(n) < expit(-0.5 + 0.7 * w + 0.4 * a + 0.5 * b + 0.6 * l)).astype(int)
    frame = pd.DataFrame({"W": w, "A1": a, "A2": b, "L2": l, "Y": y})
    plans = {"never": (0, 0), "first": (1, 0), "second": (0, 1), "always": (1, 1)}

    def columns(label, h, w):
        return np.column_stack(
            [
                np.ones(len(w)),
                *[np.full(len(w), float(label == k)) for k in ("first", "second", "always")],
                w.W,
            ]
        )

    f = LTMLE(
        plans,
        reference=None,
        msm=MSM(design=columns, terms=("1", "first", "second", "always", "W"), design_kind="known"),
        n_folds=1,
        random_state=1,
        simultaneous=False,
        outcome_learner=GLM(),
        pseudo_learner=GLM(),
        treatment_learner=GLM(),
    ).fit(frame, treatment=["A1", "A2"], baseline=["W"], time_varying=[[], ["L2"]], outcome="Y")
    e = f["msm_regimen[always]"]
    assert e.supplies_inference
    np.testing.assert_allclose(
        [e.psi, e.bound_ratio, e.omission_reach], [0.180207, 0.992752, 0.032608], atol=1e-6, rtol=0
    )


def test_unknown_and_overflow():
    from cleverly.longitudinal.estimator import _coefficient_reading
    from cleverly.longitudinal.sequential import omitted_curve

    step = SimpleNamespace(
        time=1,
        trained_on=np.ones(3, bool),
        clever=np.ones(3),
        pseudo_outcome=np.zeros(3),
        targeted=np.zeros(3),
    )
    omitted = omitted_curve([step], np.zeros((3, 1)), np.ones((3, 1)), np.array([1.0, 0.0, -0.0]))
    np.testing.assert_array_equal(omitted, [np.inf, 0, 0])
    data = SimpleNamespace(n=3, cluster=None, is_weighted=False)
    reading = _coefficient_reading(data, np.arange(3.0), (np.full(3, 1e300), 0.0))
    assert reading.bound_ratio == 0 and reading.omission_reach == np.inf
    data.cluster = np.zeros(3, int)
    data.weights = np.ones(3)
    assert _coefficient_reading(data, np.arange(3.0), (omitted, 1.0)) == (None,) * 4


@pytest.mark.parametrize("route", ["refit", "jackknife"])
def test_one_withheld_refit(route, monkeypatch):
    from cleverly.longitudinal import estimator
    from tests.unit.test_replicate_projection_fits import THIN, VARIANCES, longitudinal

    reading = estimator._coefficient_reading
    calls = []

    def once(data, curve, values):
        result = reading(data, curve, values)
        calls.append(result)
        if len(calls) == 4:
            return result._replace(bound_ratio=0.9, omission_reach=1.0)
        return result

    monkeypatch.setattr(estimator, "_coefficient_reading", once)
    result = longitudinal(
        LTMLE,
        THIN,
        clustered=route == "jackknife",
        **{k: v for k, v in VARIANCES[route].items() if k != "cross_fit"},
    )
    assert len(calls) > 6
    first, *others = result.estimates.values()
    assert first.inference == (
        "replicate_refit_plugin" if route == "refit" else "jackknife_refit_plugin"
    )
    assert any(e.supplies_inference for e in others)


def test_diagnostic_bootstrap():
    result = weighted(LTMLE, 1, n_bootstrap=3)
    assert result.bootstrap is not None
    e = result["msm_regimen[diff]"]
    assert not e.supplies_inference
    replay(loads(dumps(result)))


def test_node_isolation():
    from unittest.mock import patch

    from cleverly.longitudinal import blip

    original = blip._blip_omissions

    def no_outer(*args, **kwargs):
        return tuple((None, 0.0) for _ in original(*args, **kwargs))

    with patch.object(blip, "_blip_omissions", no_outer):
        f = censored(-1, None)
    assert any(
        e.inference == "truncated_cumulative_plugin"
        for e in f._node_fits[f._node(2)].estimates.values()
    )
    assert all(e.supplies_inference for e in f.estimates.values())


def test_changed_bound_reads_that_bound():
    f = weighted(LTMLE, 1)
    replayed = _refit_bound(f, f._repeats[0], (0.3, 1.0)).estimates
    for name, item in weighted(LTMLE, 1, bound=0.3).items():
        assert item.bound_ratio != pytest.approx(f[name].bound_ratio, abs=0.01)
        assert replayed[name].bound_ratio == pytest.approx(item.bound_ratio, rel=1e-9)
        assert replayed[name].omission_reach == pytest.approx(item.omission_reach, rel=1e-9)


def test_withheld_coefficient_drops_the_cluster_reference():
    from cleverly.inference.results import smooth_contrast

    f = weighted(LTMLE, 1, clusters=39)
    names = list(f.estimates)
    # F28 is the reason of a shown interval with few clusters. This coefficient shows none.
    assert all("F28" not in f[name].support.evidence for name in names)
    shown = replace(
        f[names[0]], inference="few_cluster_plugin", reference_df=37.0, deciding_df=37.0
    )
    difference = smooth_contrast(
        dict(f.estimates) | {names[0]: shown},
        lambda v: v[0] - v[1],
        names,
        n=f.data.n,
        cluster=f.data.cluster,
        gradient=lambda v: np.array([1.0, -1.0]),
    )
    assert difference.inference == "truncated_cumulative_plugin"
    assert difference.reference_df is difference.deciding_df is None


def _several_blocks():
    """Four visits with events and losses, three levels at each visit, weights and 30 clusters."""
    rng = np.random.default_rng(3)
    n = 12000
    w = rng.normal(size=n)
    frame = {"W": w}
    alive = np.ones(n, bool)
    event = np.zeros(n, bool)
    for t in range(1, 5):
        a = rng.integers(0, 3 if t == 3 else 2, n).astype(float)
        kept = rng.random(n) < expit(0.6 + 0.8 * w + 0.3 * a)
        died = rng.random(n) < expit(-1.5 + 0.4 * w + 0.4 * a)
        frame[f"A{t}"] = np.where(alive, a, np.nan)
        frame[f"C{t}"] = np.where(alive, kept.astype(float), np.nan)
        frame[f"Y{t}"] = np.where(event, 1.0, np.where(alive & kept, died.astype(float), np.nan))
        event |= alive & kept & died
        alive &= kept & ~died
    frame["w"] = rng.uniform(0.2, 1.8, n)
    frame["w"][::23] = 0
    frame["id"] = np.arange(n) % 30
    return pd.DataFrame(frame)


def test_every_horizon_and_level_reads_its_own_cells():
    """Two prefix visits, two horizons and two contrasts, against sums written from the frame."""
    from cleverly.learners import GLM
    from tests.studies.msm_cumulative_bound import _size as size

    d = _several_blocks()
    n, bound = len(d), 0.35
    f = BlipProjection(
        [3],
        features={3: ["W"]},
        g_bounds=(bound, 1.0),
        n_folds=1,
        outcome_learner=GLM(),
        pseudo_learner=GLM(),
        treatment_learner=GLM(),
        simultaneous=False,
        random_state=1,
    ).fit(
        d,
        outcome=[f"Y{t}" for t in range(1, 5)],
        treatment=[f"A{t}" for t in range(1, 5)],
        censoring=[f"C{t}" for t in range(1, 5)],
        baseline=["W"],
        weights="w",
        id="id",
    )
    w, codes = f.data.weights, f.data.cluster
    # A row that had its event leaves C empty from the next visit on.
    seen = [d[f"C{t}"].to_numpy() == 1 for t in (1, 2)]
    survived = [seen[t] & (d[f"Y{t + 1}"].to_numpy() == 0) for t in (0, 1)]
    at_risk = [np.ones(n, bool), survived[0]]
    rows = survived[1]
    raw = np.cumprod(f.retention.factors[:, :2], axis=1)
    b = np.maximum(raw, bound)
    node, inner, stage = f.config.nodes[0], f._node_fits[f._node(3)], f.prefix_fits[0]
    names = list(f.blip(3)["name"])
    assert (len(node.slots), len(node.contrasts), len(names)) == (2, 2, 8)
    phi = np.column_stack([np.ones(rows.sum()), d.W.to_numpy()[rows]])
    gram = stage.means[-3:]
    inverse = np.linalg.inv(gram[[0, 1, 1, 2]].reshape(2, 2))
    values = [*stage.targeted, stage.target]
    scale = inner.scaler.range
    cells = {(str(c.regimen.label), c.horizon): c for m in inner.msm_fits for c in m.fits}
    share = np.bincount(codes, w) / w.sum()

    def spread(curve):
        total = np.bincount(codes, curve)
        g = len(total)
        return (g - 1) / (g * n**2) * np.sum(((total - share * total.sum()) / (1 - share)) ** 2)

    for index, name in enumerate(names):
        block, j = divmod(index, 2)
        slot, level = divmod(block, 2)
        horizon = node.slots[slot][1] - 2
        beta = inverse @ stage.means[2 * block : 2 * block + 2]
        arms = [cells[str(k), horizon] for k in (node.contrasts[level], node.reference)]

        def project(v, block=block, beta=beta, j=j):
            moved = np.column_stack(
                [v[:, -3] * beta[0] + v[:, -2] * beta[1], v[:, -2] * beta[0] + v[:, -1] * beta[1]]
            )
            return (v[:, 2 * block : 2 * block + 2] - moved) @ inverse[j]

        steps = [
            np.where(
                seen[s],
                project(np.where(survived[s][:, None], values[s + 1], 0.0) - values[s]),
                0.0,
            )
            for s in (0, 1)
        ]
        loading = phi @ inverse[j]

        def curve(product, restored, steps=steps, loading=loading, arms=arms, project=project):
            total = project(stage.targeted[0] - stage.means)
            for s in (0, 1):
                total = total + np.where(seen[s], steps[s] / product[:, s], 0.0)
            for sign, cell in zip((1, -1), arms, strict=True):
                for step in cell.steps:
                    t = step.time - 1
                    r = cell.cumulative[:, t] / cell.cumulative_unbounded[:, t] if restored else 1.0
                    part = step.clever * r * (step.pseudo_outcome - step.targeted) * scale
                    total[rows] += sign * loading / product[rows, 1] * step.trained_on * part
            return w * total

        first = curve(b, False)
        omitted = curve(raw, True) - first
        mass = (w / b[:, 1])[rows]
        error = later = 0.0
        for cell in arms:
            suffix = 0.0
            for step in reversed(cell.steps):
                t = step.time - 1
                g, h = cell.cumulative_unbounded[:, t], cell.cumulative[:, t]
                residual = scale * (step.pseudo_outcome - step.targeted)
                on = step.trained_on
                suffix += size(residual, mass * abs(loading) * step.clever, g, h, on)
                later += size(residual * loading, mass * step.clever, g, h, on)
                reached = inner.data.at_risk(cell.assignment, step.time)
                before = 1 / cell.cumulative[:, t - 1] if t else 1.0
                gone = mass * abs(loading) * before * np.maximum(0, 1 - g / h)
                error += suffix * gone[reached].sum() / n
        for s in (1, 0):
            later += size(steps[s], w / b[:, s], raw[:, s], b[:, s], seen[s])
            before = 1 / b[:, 0] if s else 1.0
            error += later * (w * before * (1 - raw[:, s] / b[:, s]))[at_risk[s]].sum() / n
        item = f[name]
        ratio = np.sqrt(spread(first) / (spread(first + omitted) + omitted.mean() ** 2))
        np.testing.assert_allclose(item.first_order_curve, first, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(item.omitted_curve, omitted, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(
            [item.bound_ratio, item.omission_reach],
            [ratio, error / np.sqrt(spread(first))],
            rtol=1e-9,
        )
        assert item.inference == "truncated_cumulative_plugin"
        assert "F28" not in item.support.evidence
