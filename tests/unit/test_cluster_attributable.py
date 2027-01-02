"""Independent unit and fitted checks for clustered attributable intervals."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import _hidden as h


def extrap(i=1):
    rng = np.random.default_rng([0x728CA41, 91, i])
    w, a = rng.binomial(1, 0.5, (2, 2000))
    r = rng.binomial(1, np.where(a * w, 0.002, 0.9))
    y = rng.binomial(1, np.array([[0.01, 0.30], [0.05, 0.01]])[a, w])
    return pd.DataFrame(
        {"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan), "Z": np.arange(len(a)) // 4}
    )


def fit(frame, **kwargs):
    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    def interaction():
        return make_pipeline(PolynomialFeatures(2, interaction_only=True), lr())

    return (
        TMLE(
            outcome_learner=interaction(),
            treatment_learner=lr(),
            missingness_learner=interaction(),
            cross_fit=True,
            n_folds=5,
            random_state=791428,
            simultaneous=False,
            estimands=("ey0", "ey_obs", "par", "paf"),
        )
        .fit(frame, treatment="A", outcome="Y", delta="R", covariates=["W"], **kwargs)
        .single()
    )


def test_empty_noise(monkeypatch):
    d = extrap()
    result = fit(d, id="Z")
    # In extrap the PAR slope still wins. Make the exact movement decisive
    # on a different law with a small group and alternating unit sizes.
    rng = np.random.default_rng([781045221, 57, 8])
    w = rng.binomial(1, 0.077, 840)
    a = rng.integers(0, 2, 840)
    r = rng.binomial(1, np.where(a * w, 0.003, 0.83))
    y = rng.binomial(1, 0.13 + 0.07 * a + 0.17 * w)
    small = pd.DataFrame(
        {
            "W": w,
            "A": a,
            "R": r,
            "Y": np.where(r, y, np.nan),
            "Z": np.repeat(np.arange(210), [1, 7] * 105),
        }
    )
    assert not r[(w == 1) & (a == 1)].any()
    par = fit(small, id="Z")["par"]
    x = result["paf"]
    assert x._added > 0
    assert x._contrast.bound == pytest.approx(0.415911, abs=1e-5)
    assert np.diff(x.ci).item() == pytest.approx(2.538, abs=0.001)
    monkeypatch.setattr(h, "_empty_squared", lambda d, s, t: np.zeros_like(d))
    old = fit(d, id="Z")
    assert old["paf"]._contrast.bound == pytest.approx(0.293465, abs=1e-5)
    assert np.diff(old["paf"].ci).item() == pytest.approx(2.133, abs=0.001)
    assert old["par"].ci == result["par"].ci
    control = fit(small, id="Z")["par"]
    assert par.psi == control.psi
    assert par._added > control._added
    assert par.ci[0] < control.ci[0] < control.ci[1] < par.ci[1]


def test_signed_par_empty_folds():
    from tests.unit.test_correlated_contrast_interval import _record

    # A common endpoint cancels from O'-B' on the received reference arm.
    # Signed changes .4 and -.2 average to .1, even with unequal fold sizes.
    arm = _record(np.ones(7, int), np.full(7, np.nan), 1.0, g=np.full(7, 0.99))
    natural = replace(arm, chances=(np.tile([0.01, 0.99], (7, 1)),), response=np.ones((7, 2)))
    ratio = (
        (3, 0.6, 0.2, np.full(3, 0.6), np.full(3, 0.2)),
        (4, 0.3, 0.5, np.full(4, 0.3), np.full(4, 0.5)),
    )
    # The same unit contributes .3 and -.1. Its averaged noise is .1.
    curve = np.repeat([0.1, -0.025], [3, 4])
    gross = h.observed_variance(
        arm,
        natural,
        0.05,
        (-1.0, 1.0),
        ratio=ratio,
        grouped=(np.zeros(7, int), (np.zeros(7), curve)),
        fraction=False,
    )
    z = h.reference_quantile(0.05)
    # The unreceived arm contributes its .01 slope floor.
    assert gross == pytest.approx((0.01**2 + 0.1**2 + 2 * z * 0.1**2) / z**2, abs=1e-14)


@pytest.mark.parametrize("key", ["par", "paf"])
def test_replacement(key):
    x = fit(extrap(), id="Z")[key]
    assert x._contrast is not None and x._contrast.grouped
    x = replace(
        x, _contrast=replace(x._contrast, bound=0.04), node=SimpleNamespace(node_variance=0.01)
    )
    for _ in range(2):
        x = replace(x)
        assert x._added == pytest.approx(0.03)
        assert x.std_error**2 == pytest.approx(x.variance + 0.03)
    assert replace(x, _contrast=replace(x._contrast, bound=0.009))._added == 0


def test_fold_noise():
    group = np.array([0, 0, 1, 1, 1])
    units = np.array([0, 1, 0, 1, 1])
    i = np.array([1.0, 2.0, -1.0, 2.0, 3.0])
    n = np.array([2.0, 1.0, -2.0, 1.0, 2.0])
    b = np.array([[0.2, 0.2], [0.3, 0.4]])
    o = np.array([[0.5, 0.5], [0.4, 0.2]])
    expected = []
    for x, y in zip(b, o, strict=True):
        amounts = (-i / y[group] + x[group] * n / y[group] ** 2) / 2
        expected.append(2 * np.linalg.norm(np.bincount(units, weights=amounts)))
    for labels in (units, 1 - units):
        noise = h._cluster_noise(group, labels, i, n, 2, 2.0)
        np.testing.assert_allclose(noise(b, o), expected)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_agreement(value):
    from tests.unit.test_correlated_contrast_interval import _record

    # Only the reference arm agrees. The other arm has both outcomes.
    a = np.array([1, 1, 1, 1, 1, 0, 0])
    y = np.array([value] * 4 + [1 - value, 1.0, 0.0])
    w = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    units = np.array([0, 0, 0, 0, 0, 1, 2])

    def bound(ids):
        arm = _record(a, y, 1.0, w=w)
        natural = replace(arm, chances=(np.full((7, 2), 0.5),), response=np.ones((7, 2)))
        return h.observed_variance(
            arm, natural, 0.05, (-1.0, 1.0), grouped=(ids, None), fraction=False
        )

    z = h.reference_quantile(0.05)
    assert bound(units) == pytest.approx((0.5 * 0.975 / z) ** 2)
    assert bound(np.arange(7)) == pytest.approx((0.5 * (1 - 0.025**0.25) / z) ** 2)
    y[1] = 1 - value
    assert bound(units) == 0
    y[1] = value
    w[4] = 1.0
    assert bound(units) == 0


def test_signed_credit():
    x = np.array([2.0, -1.0, 3.0])
    assert h._cluster_credit(x, np.array([3, 3, 8])) == 10
    assert h._cluster_credit(x, np.arange(3)) == 14


def test_empty_cases():
    x = np.array([0.4, 0.2])
    np.testing.assert_allclose(h._empty_squared(x, 0.3, np.full(2, 0.3)), x**2 + 0.6 * x)
    assert (h._empty_squared(x, 0.3, np.zeros(2)) < x**2).all()
    a = np.array([0.5])
    spacing = np.spacing(0.5)
    for steps in (8, 9):
        assert h._moved_means(a, a, a, a, a, np.array([steps * spacing]))[2].item() == (steps == 9)


def test_signed_candidates():
    # A common risk .5 replaces .9 and .3, O=1. A third fold is untouched.
    cuts = (np.arange(2), np.array([1]), np.array([0.0]), np.array([0.5]))
    one = np.ones(2)
    zero = np.zeros(2)

    def evaluate(k, received):
        return h._ratio_reach(
            cuts,
            np.arange(2),
            one,
            one,
            received,
            np.array([0.9, 0.3]),
            one,
            one,
            one,
            0.0,
            np.array([0.9, 0.3, 0.6])[:k],
            np.ones(k),
            0.05,
            noise=lambda *_: pytest.fail("agreeing prefix"),
        )

    assert evaluate(2, zero) == pytest.approx(0.1)
    assert evaluate(3, zero) == pytest.approx(0.2 / 3)
    assert evaluate(2, 2 * one) == 0


def test_readers():
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference import Transform
    from cleverly.inference.results import estimate_covariance, transform_estimate

    f = fit(extrap(), id="Z")
    saved = loads(dumps(f))
    for key in ("par", "paf"):
        x = f[key]
        assert saved[key].ci == x.ci
        assert x._added > 0
        assert estimate_covariance({key: x}, None, cluster=f.data.cluster)[0, 0] == pytest.approx(
            x.std_error**2
        )
        assert x.wald_test(x.ci[0]).pvalue == pytest.approx(0.05, abs=1e-7)
        mapped = transform_estimate(
            x,
            Transform("double", lambda t: 2 * t, lambda t: t / 2, lambda t: 2.0),
            cluster=f.data.cluster,
        )
        assert mapped._added == pytest.approx(4 * x._added)
        assert replace(x, inference="separated_score_plugin")._added == 0
        stamp = replace(x, reference_df=17.0)
        assert stamp.stamped_df == 17 and stamp._added == x._added
        frame = f.to_frame().set_index("estimand").loc[key]
        assert [frame.ci_lower, frame.ci_upper, frame.std_err] == pytest.approx(
            [*x.ci, x.std_error]
        )


def test_exact_law():
    from itertools import product

    w, a, d, y = np.array(list(product(range(2), repeat=4))).T
    g = 0.3 + 0.3 * w
    p = 0.6 + 0.1 * a - 0.2 * w
    q = 0.2 + 0.15 * w + 0.1 * a
    weight = 1.0 + 2 * w

    def mass(x, bit):
        return np.where(bit, x, 1 - x)

    prob = 0.5 * mass(g, a) * mass(p, d) * mass(q, y)

    def target(v):
        def avg(x):
            return np.average(x, weights=v * weight)

        risks = np.array(
            [
                [np.average(y, weights=v * weight * d * (a == i) * (w == j)) for j in (0, 1)]
                for i in (0, 1)
            ]
        )
        b, o = avg(risks[0, w]), avg(risks[a, w])
        return np.array([b, o, o - b, 1 - b / o])

    b, o, _par, paf = target(prob)
    assert [b, o] == pytest.approx([0.3125, 0.365])
    for dg, dp, dq in ((0.08, 0, 0), (0, -0.1, 0), (0, 0, 0.07), (0.08, -0.1, 0.07)):
        for ref, truth in ((True, b), (False, o)):
            mu = q + dq - (0.1 * a if ref else 0)
            response = p - 0.1 * a if ref else p
            denom = (1 - g - dg if ref else 1) * (response + dp)
            true = (1 - g if ref else 1) * response
            score = (1 - a if ref else 1) * d * (y - mu) / denom
            assert np.average(mu + score - truth, weights=prob * weight) == pytest.approx(
                np.average(dq * (1 - true / denom), weights=prob * weight), abs=1e-14
            )
    i = 0.2 + 0.15 * w - b + (1 - a) * d * (y - q) / ((1 - g) * p)
    n = q - o + d * (y - q) / p
    curves = np.stack([i, n, n - i, -i / o + b * n / o**2])
    for c in range(5):
        change = prob * (np.arange(16) % 5 == c)
        diff = (target(prob + 1e-5 * change) - target(prob - 1e-5 * change)) / 2e-5
        np.testing.assert_allclose(diff, curves @ (weight * change) / (prob @ weight), atol=1e-10)
    u, v = 0.04, -0.03
    assert 1 - (b + u) / (o + v) - paf + u / o - b * v / o**2 == pytest.approx(
        v * (o * u - b * v) / (o**2 * (o + v))
    )


def test_zero_shift_and_blocking(monkeypatch):
    from cleverly.sensitivity._tilt_targeting import targeted_tilt_estimates
    from cleverly.sensitivity.missingness import _tilt_targets

    d = extrap()
    f = fit(d, id="Z")
    monkeypatch.setattr(h, "_CUT_BLOCK", 1)
    blocked = fit(d, id="Z")
    estimates, _ = targeted_tilt_estimates(
        f, f.repeats[0], list(_tilt_targets(f).values()), 0.0, dict.fromkeys(f.data.arm_codes, 1.0)
    )
    for k in ("par", "paf"):
        assert estimates[k]._added == pytest.approx(f[k]._added)
        assert blocked[k]._added == pytest.approx(f[k]._added)


@pytest.mark.parametrize("arms", [2, 3])
def test_weighted_strata(arms):
    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    frame = _frame(arms=arms, n=1200)
    frame["id"] = np.arange(len(frame)) // 4
    frame["wt"] = np.where(np.arange(len(frame)) % 13, 1.0 + frame.W2, 0.0)
    estimator = _estimator(("par", "paf"), cross_fit=False, reference=1.0)

    def estimate(d):
        return estimator.fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            weights="wt",
            id="id",
            strata="W2",
        ).single()

    f = estimate(frame)
    other = estimate(frame.iloc[::-1].assign(wt=37 * frame.wt).reset_index(drop=True))
    for name, x in f.estimates.items():
        assert x._contrast.grouped
        assert x._added == pytest.approx(other[name]._added, abs=1e-10)
        assert x.psi == pytest.approx(other[name].psi, abs=1e-10)


def test_stratum_credit():
    from cleverly.inference.influence import _PolicyInterval

    x = fit(extrap(), id="Z")["par"]
    parts = [
        replace(
            x, _contrast=replace(x._contrast, bound=b), node=SimpleNamespace(node_variance=0.01)
        )
        for b in (0.04, 0.06)
    ]
    mixture = _PolicyInterval.mixture(parts, [0.25, 0.75])
    total = replace(parts[0], _contrast=mixture)
    assert total._added == pytest.approx(0.25**2 * 0.03 + 0.75**2 * 0.05)


def test_delayed_t():
    frame = extrap()
    frame.Z = np.arange(len(frame))
    x = fit(frame, id="Z")["paf"]
    assert x.stamped_df is None and not x._contrast.grouped
    assert x._contrast.on_stamp is not None
    for stamp in ({"reference_df": 17.0}, {"curve_t_reference": True}):
        stamped = replace(x, **stamp)
        assert stamped._contrast.grouped
        assert stamped._contrast.bound == x._contrast.on_stamp
        assert stamped._added > 0
        assert replace(stamped)._added == stamped._added


def test_grouped_difference_with_surfaces():
    from tests.unit.test_correlated_contrast_interval import _record

    # Four copies supply one agreeing unit. Replacing the risk changes B by q
    # and O by 4q/6. The slope floor is only 0.1q. No fraction curves exist.
    y = np.array([0.0] * 5 + [1.0])
    arm = _record(np.array([1] * 4 + [0, 0]), y, 1.0, g=np.full(6, 0.9))
    natural = replace(arm, chances=(np.tile([0.1, 0.9], (6, 1)),), response=np.ones((6, 2)))
    bound = h.observed_variance(
        arm,
        natural,
        0.05,
        (-1.0, 1.0),
        ratio=((6, 0.0, y.mean(), np.zeros(6), y),),
        grouped=(np.array([0, 0, 0, 0, 1, 2]), None),
        fraction=False,
    )
    assert bound == pytest.approx((0.975 / 3 / h.reference_quantile(0.05)) ** 2)
    # On the native grouped path, a responding cut retains just the slope.
    native = h.observed_variance(
        arm,
        natural,
        0.05,
        (-1.0, 1.0),
        ratio=((6, 0.0, y.mean(), np.zeros(6), y),),
        grouped=(np.array([0, 0, 0, 0, 1, 2]), (np.zeros(6), y)),
        fraction=False,
    )
    assert native == pytest.approx((0.975 * 0.1 / h.reference_quantile(0.05)) ** 2)


def test_grouped_targets_share_fit():
    from cleverly.sensitivity._tilt_targeting import targeted_tilt_estimates
    from cleverly.sensitivity.missingness import _tilt_targets
    from tests.unit.test_missingness_tilt_targeted import _with_reported_leverage
    from tests.unit.test_policy_ratio_interval import _direct_mar, _mar_data, _mar_fit

    data = _mar_data()
    ids = np.arange(len(data)) // 4
    names = ("ey0", "ey1", "ey_obs", "ate", "rr", "par", "paf")
    f = _mar_fit(data.assign(Z=ids), names, id="Z")
    for key in ("ey1", "ate", "rr"):
        e = f[key]
        node = 0 if e.node is None else e.node.node_variance
        assert e._added == pytest.approx(_direct_mar(f, key, ids) - node, abs=1e-11, rel=1e-11)
    for shift in (-1.0, 0.0, 1.0):
        estimates, _ = targeted_tilt_estimates(
            f,
            f.repeats[0],
            list(_tilt_targets(f).values()),
            shift,
            dict.fromkeys(f.data.arm_codes, 1.0),
        )
        for key in ("par", "paf"):
            assert f[key]._contrast.grouped
            if shift:
                assert estimates[key]._contrast is None
            else:
                assert estimates[key]._contrast == f[key]._contrast
                np.testing.assert_allclose(
                    _with_reported_leverage(estimates[key], f[key]).ci,
                    f[key].ci,
                    atol=1e-12,
                    rtol=0,
                )
