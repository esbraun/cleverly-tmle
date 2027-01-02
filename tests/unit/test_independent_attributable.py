"""Independent empty prefixes retain the paired sampling noise."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.estimators import TMLE
from cleverly.inference import _hidden as h
from cleverly.sensitivity.missingness import missingness_tilt
from tests.unit.test_correlated_contrast_interval import _record
from tests.unit.test_policy_ratio_interval import _ix, _lr


@pytest.mark.parametrize(
    "j,i,name,end,expected",
    [(3, 9, "par", 1, 0.00766348), (0, 4, "paf", 0, -0.797706), (2, 55, "par", 1, 0.004690)],
)
def test_empty_witness(j, i, name, end, expected):
    rng = np.random.default_rng([433970121, j + 1, i, 84, 39])
    w = rng.binomial(1, 0.5 if j == 0 else 0.012, 2000)
    a = rng.binomial(1, 0.5, len(w))
    focal = w * a == 1
    r = rng.binomial(1, np.where(focal, 0.002 if j == 0 else 0.02, 0.9))
    q = np.array([[0.01, 0.30], [0.05, 0.01]])[a, w] if j == 0 else np.where(focal, 0.9, 0.05)
    data = pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, rng.binomial(1, q), np.nan)})
    f = (
        TMLE(
            outcome_learner=_ix(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=j != 3,
            n_folds=5,
            simultaneous=False,
            random_state=71,
            estimands=("par", "paf", "ey0", "ey_obs"),
        )
        .fit(data, outcome="Y", treatment="A", delta="R", covariates=["W"])
        .single()
    )
    limit = f[name].ci[end]
    if j == 2:
        from cleverly.sensitivity._tilt_targeting import targeted_tilt_estimates
        from cleverly.sensitivity.missingness import _tilt_targets

        split, _ = targeted_tilt_estimates(
            f, f.repeats[0], list(_tilt_targets(f).values()), -1.0, {0: 1.0, 1: 1.0}
        )
        assert split[name].ci[end] == pytest.approx(expected, abs=1e-6)
        expected = 0.00469626  # Public report applies arm leverage after the split.
        limit = (
            missingness_tilt(f, [-1.0], estimands=["par", "paf"])
            .to_frame()
            .set_index("estimand")
            .loc[name, "ci_upper"]
        )
    assert limit == pytest.approx(expected, abs=1e-6)


def test_signed_empty():
    arm = _record(np.ones(7, int), np.full(7, np.nan), 1.0, g=np.full(7, 0.99))
    natural = replace(arm, chances=(np.tile([0.01, 0.99], (7, 1)),), response=np.ones((7, 2)))
    ratio = (
        (3, 0.6, 0.2, np.full(3, 0.6), np.full(3, 0.2)),
        (4, 0.3, 0.5, np.full(4, 0.3), np.full(4, 0.5)),
    )
    curve = np.repeat([0.1, -0.025], [3, 4])
    actual = h.observed_variance(
        arm, natural, 0.05, (-1.0, 1.0), ratio=ratio, iid=(curve, 2 * curve), fraction=False
    )
    z = h.reference_quantile(0.05)
    assert actual == pytest.approx(
        (0.01**2 + 0.1**2 + 2 * z * 0.1 * np.sqrt(0.0325) / 2) / z**2, abs=1e-14
    )


def test_noisy_inputs():
    from tests.unit.test_policy_ratio_interval import _enumerated_fraction

    rng = np.random.default_rng([433970122, 1, 0, 84, 39])
    n = 12
    a = np.arange(n) % 2
    y = np.array([np.nan] * 4 + [0.0, 1.0, 1.0, 0.0] * 2)
    w = rng.uniform(0.2, 2, n)
    w[-1] = 0
    arm = _record(a, y, 0.0, q=np.linspace(0.01, 0.8, n), w=w)
    nat = replace(arm, chances=(np.full((n, 2), 0.5),), response=np.ones((n, 2)))
    F, D = rng.uniform(0.01, 0.8, (2, n))
    B, O = np.average([F, D], axis=1, weights=w)
    iid = tuple(rng.normal(0, 0.02, (2, n)))
    expected = _enumerated_fraction(arm, nat, B, O, 0.05, F, D, iid)
    z = h.observed_variance(arm, nat, 0.05, (-1 / O, B / O**2), ratio=((n, B, O, F, D),), iid=iid)
    np.testing.assert_allclose(z, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("pw,shift", [(0.5, 0.0), (0.012, -1.0), (0.008, 0.0)])
def test_weighted_atoms(pw, shift):
    """Differentiate the finite law, including response selection under a shift."""
    from itertools import product

    from cleverly.sensitivity._tilt_targeting import (
        TiltSolve,
        arm_mean_curves,
        natural_course_curve,
    )

    w, a, r, y = np.array(list(product(range(2), repeat=4))).T
    focal = (a * w) == 1
    q = np.array([[0.01, 0.30], [0.05, 0.01]])[a, w] if pw == 0.5 else np.where(focal, 0.9, 0.05)
    p = np.where(focal, 0.002 if pw == 0.5 else 0.02, 0.9)

    def mass(x, b):
        return np.where(b, x, 1 - x)

    prob = mass(pw, w) * 0.5 * mass(p, r) * mass(q, y)
    weight = 1.0 + 2 * w
    odds = np.exp(shift)

    def risk(x, z):
        return z * x + (1 - z) * odds * x / (1 + (odds - 1) * x)

    def target(v):
        def avg(x):
            return np.average(x, weights=v * weight)

        table = np.empty((2, 2))
        for i, j in product(range(2), repeat=2):
            m = v * weight * (a == i) * (w == j)
            table[i, j] = risk(np.average(y, weights=m * r), np.average(r, weights=m))
        b, o = avg(table[0, w]), avg(table[a, w])
        return np.array([b, o, o - b, 1 - b / o])

    b, o, _, paf = target(prob)
    Q = (
        np.column_stack([np.where(w, 0.30, 0.01), np.where(w, 0.01, 0.05)])
        if pw == 0.5
        else np.column_stack([np.full(len(w), 0.05), np.where(w, 0.9, 0.05)])
    )
    P = np.column_stack([np.full(len(w), 0.9), np.where(w, 0.002 if pw == 0.5 else 0.02, 0.9)])
    for dq, dp, dg in [
        (0.0, 0.0, 0.0),
        (0.015, 0.0, 0.0),
        (0.0, 0.02, 0.0),
        (0.0, 0.0, 0.08),
        (0.015, 0.02, 0.08),
    ]:
        solve = TiltSolve(Q + dq, P + dp, True, 1, 0.0)
        args = (solve, y, r.astype(bool), a, len(w) * prob * weight / (prob @ weight))
        gamma = np.full(2, shift)
        means, ic = arm_mean_curves(*args, np.tile([0.5 + dg, 0.5 - dg], (len(w), 1)), gamma)
        obs, n = natural_course_curve(*args, gamma)
        i = ic[:, 0]
        if not (dq or dp or dg):
            curves = np.stack([i, n, n - i, -i / o + b * n / o**2]) / len(w)
            for k in range(len(w)):
                step = np.eye(len(w))[k] * prob[k]
                diff = (target(prob + 1e-5 * step) - target(prob - 1e-5 * step)) / 2e-5
                np.testing.assert_allclose(diff, curves[:, k], atol=1e-10, rtol=1e-9)
        for ref, truth, value, curve in [(True, b, means[0], i), (False, o, obs, n)]:
            ix = (np.arange(len(w)), np.zeros_like(a) if ref else a)
            x, z = Q[ix] + dq, P[ix] + dp
            h0 = odds * x / (1 + (odds - 1) * x)
            slope = z + (1 - z) * odds / (1 + (odds - 1) * x) ** 2
            # Exact rational Taylor remainder of the shifted regression.
            second = (1 - z + dp) * odds * (1 - odds) * dq**2 / (
                (1 + (odds - 1) * x) ** 2 * (1 + (odds - 1) * (x - dq))
            ) + dq * dp * (1 - odds / (1 + (odds - 1) * x) ** 2)
            bias = slope * dq * dp / z - second
            if ref:
                bias += (0.5 / (0.5 + dg) - 1) * (-slope * (z - dp) * dq / z - (x - h0) * dp)
            assert value + curve.mean() - truth == pytest.approx(
                np.average(bias, weights=prob * weight), abs=1e-10
            )
        u, v = means[0] - b, obs - o
        assert 1 - means[0] / obs - paf + u / o - b * v / o**2 == pytest.approx(
            v * (o * u - b * v) / (o**2 * obs), abs=1e-10
        )


def test_spacing():
    one = np.ones(2)
    moves = np.array([8.0, 9.0]) * np.spacing(0.5)
    _, o, valid = h._moved_means(one, 0.5 * one, one, 0.5 * one, one, moves)
    np.testing.assert_array_equal(o, moves)
    np.testing.assert_array_equal(valid, [False, True])


def test_trailing_mask():
    b = np.array([0.15, 0.2, 0.3])
    o = np.array([0.25, 0.4, 0.6])
    group = np.arange(3)
    i, n = np.array([[0.02, 0.04, 0.08], [0.01, -0.03, 0.05]])
    z = h.reference_quantile(0.05)
    noise = h._cluster_noise(group, group, i, n, 3, z)
    x = np.ones(2)
    cuts = h._qualifying_cuts(x, x * np.nan, 0.05, None)
    actual = h._ratio_reach(
        cuts, group[:2], x * 0.2, x, x, x * 0.15, x * 0.25, x, x, 0.0, b, o, 0.05, noise=noise
    )

    def radius(B, O):
        return z * np.linalg.norm(-i / O + B * n / O**2) / 3

    candidates = []
    for t in [0.0, 1.0]:
        B = b + np.array([0.2, 0.2, 0]) * (t - 0.15)
        O = o + np.array([0.2, 0.2, 0]) * (t - 0.25)
        d = abs(np.mean(b / o - B / O))
        candidates.extend([d, np.sqrt(max(0, (d + radius(B, O)) ** 2 - radius(b, o) ** 2))])
    assert actual == pytest.approx(max(candidates), abs=1e-10)


def test_nonfinite_and_credit(monkeypatch):
    monkeypatch.setattr(h, "_CUT_BLOCK", 1)
    a = np.array([1, 1, 0, 1])
    y = np.array([np.nan, np.nan, 0.0, 1.0])
    arm = _record(a, y, 1.0, q=np.arange(4.0) / 4)
    natural = replace(arm, chances=(np.full((4, 2), 0.5),), response=np.ones((4, 2)))
    pair = ((4, 0.4, 0.2, np.full(4, 0.4), np.full(4, 0.2)),)
    monkeypatch.setattr(h, "_empty_squared", lambda d, s, m: np.full_like(d, np.nan))
    for frac, slopes in [(False, (-1.0, 1.0)), (True, (-5.0, 10.0))]:

        def bound(nat, iid, slopes=slopes, frac=frac):
            return h.observed_variance(arm, nat, 0.05, slopes, ratio=pair, fraction=frac, iid=iid)

        curves = (np.ones(4), np.arange(4.0))
        assert bound(natural, curves) == bound(natural, None)
        assert bound(replace(natural, residuals=(np.full(4, 100.0),)), curves) == 0.0


def test_zero_mass_follower():
    # The highest-ranked row carries an observed zero but no mass.
    a = np.array([1, 1, 1, 0, 0])
    y = np.array([0.0, np.nan, 1.0, 1.0, 0.0])

    def read(rows):
        w = np.array([0.0, 1.0, 1.0, 1.0, 1.0])[rows]
        arm = _record(a[rows], y[rows], 1.0, q=np.array([1.0, 0.9, 0.1, 0.2, 0.3])[rows], w=w)
        nat = replace(arm, chances=(np.full((len(w), 2), 0.5),), response=np.ones((len(w), 2)))
        return h.observed_variance(
            arm,
            nat,
            0.05,
            (-1.0, 1.0),
            ratio=((len(w), 0.8, 0.1, np.full(len(w), 0.8), np.full(len(w), 0.1)),),
            iid=(w * 0.4, w * 0.1),
            fraction=False,
        )

    assert read(slice(None)) == pytest.approx(read(slice(1, None)), abs=1e-12)


@pytest.mark.parametrize("arms", [2, 3])
def test_weighted_strata_and_readers(arms):
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate
    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    data = _frame(n=1200, arms=arms)
    data["weight"] = np.where(data.index % 13, 1.0 + data.W2, 0.0)
    model = _estimator(("par", "paf"), cross_fit=False, reference=1.0)

    def read(frame):
        return model.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            strata="W2",
            weights="weight",
        ).single()

    f = read(data)
    reverse = read(data.assign(weight=37 * data.weight).iloc[::-1].reset_index(drop=True))
    saved = loads(dumps(f))
    for name, x in f.estimates.items():
        assert saved[name].ci == x.ci
        assert x.psi == pytest.approx(reverse[name].psi, abs=1e-10)
        assert x._added == pytest.approx(reverse[name]._added, abs=1e-10)
        mapped = transform_estimate(
            x, Transform("reverse", lambda v: -2 * v, lambda v: -v / 2, lambda v: -2.0)
        )
        assert mapped._added == pytest.approx(4 * x._added)
        assert x.wald_test(x.ci[0]).pvalue == pytest.approx(0.05, abs=1e-7)
        assert replace(x, inference="separated_score_plugin")._added == 0


def test_split_payload():
    from unittest.mock import patch

    from cleverly.inference import results
    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    d = _frame(n=801).dropna().reset_index(drop=True)
    model = _estimator(("par", "paf", "ey0", "ey_obs"), cross_fit=True, cv_evaluation=True)
    with (
        patch.object(results, "attributable", wraps=results.attributable) as calls,
        patch.object(h, "observed_variance", wraps=h.observed_variance) as reads,
    ):
        model.fit(d, outcome="Y", treatment="A", covariates=["W1", "W2"])
    for fraction in [False, True]:
        local = [
            c.kwargs["iid"]
            for c in calls.call_args_list
            if c.kwargs["fold"] and (c.args[0].scale == "fraction") == fraction
        ]
        combined = next(
            c.kwargs["iid"]
            for c in reads.call_args_list
            if c.kwargs.get("fraction") is fraction and len(c.kwargs.get("ratio") or ()) > 1
        )
        assert len(local) == 10
        for j in range(2):
            np.testing.assert_array_equal(combined[j], np.concatenate([x[j] for x in local]))
