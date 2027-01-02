"""Policy ratios, attributable risks and tilted bounds."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ncx2, norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.inference import Transform, interval_reference, skew_widened_ci
from cleverly.inference._hidden import hidden_variance
from cleverly.inference.results import (
    median_covariance,
    ratio_contrast,
    smooth_contrast,
    transform_estimate,
)
from cleverly.learners.library import logistic_regression
from tests.unit.test_correlated_contrast_interval import _pair, _record
from tests.unit.test_hidden_flag import _two


def _ratio(pair=None, **kw):
    a, b = (pair or _pair()).components
    return ratio_contrast({"a": a, "b": b}, "a", "b", name="result", n=100, **kw)


def _part(u, v):
    return ((1 - 0.025**0.02) / norm.isf(0.025)) ** 2 * ((u + 0.5 * v) ** 2 + (0.5 * v) ** 2)


@pytest.mark.parametrize("kind,complement", [("rr", False), ("or", False), ("rr", True)])
def test_formula(kind, complement):
    a, b = _pair().components
    e = _ratio(kind=kind, complement=complement)

    def slope(p):
        return 1 / (p * (1 - p)) if kind == "or" else 1 / (1 - p if complement else p)

    part = _part(slope(a.psi), -slope(b.psi))
    assert e._added == pytest.approx(part)
    assert e.interval_scale == "log_skew_t"
    assert e.ci == pytest.approx(
        np.exp(
            skew_widened_ci(
                e.inference_value,
                np.sqrt(e.variance + part),
                0.05,
                df=e.effective_df,
                acceleration=e.acceleration,
            )
        )
    )


def test_disjoint():
    for kind in ("rr", "or"):
        e = _ratio(_pair(shared=False), kind=kind)
        assert not e._static_rr
        assert e.interval_scale == "log"
        assert e.ci == pytest.approx(
            np.exp(e.inference_value + np.array([-1, 1]) * norm.isf(0.025) * e.std_error)
        )
        assert e.pvalue == pytest.approx(2 * norm.sf(abs(e.inference_value / e.std_error)))


def _lr():
    return logistic_regression(C=1e6, max_iter=500)


def _ix():
    return make_pipeline(PolynomialFeatures(2, interaction_only=True), _lr())


def _paf(missing=False, repeats=1):
    n = 3000 if missing else 2000
    rng = np.random.default_rng(927)
    w = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, 0.04 if missing else 0.02, n)
    r = rng.binomial(1, 0.9 - 0.2 * a - 0.2 * w) if missing else np.ones(n)
    y = np.where(r, rng.binomial(1, 0.035 + 0.03 * w if missing else 0.05, n), np.nan)
    return (
        TMLE(
            outcome_learner=_ix() if missing else _lr(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=repeats > 1,
            n_folds=5,
            repeats=repeats,
            simultaneous=False,
            random_state=1,
            estimands=("ey0", "ey_obs", "paf", "par"),
        )
        .fit(
            pd.DataFrame({"Y": y, "A": a, "W": w, "R": r}),
            delta="R" if missing else None,
            outcome="Y",
            treatment="A",
            covariates=["W"],
        )
        .single()
    )


@pytest.mark.parametrize(
    "missing,repeats",
    [(False, 1), (False, 3), (False, 2), (True, 1)],
    ids=["paf_hidden", "paf_median", "paf_even", "paf_missing"],
)
def test_attributable(missing, repeats):
    fit = _paf(missing, repeats)
    if missing:
        from cleverly.sensitivity.missingness import missingness_tilt

        tilt = missingness_tilt(fit, [-1.0, 0.0, 1.0, 2.0])
        assert np.isfinite(tilt.column("psi")).all()
        assert tilt.summary()
    for name, e in fit.estimates.items():
        if name.startswith(("par", "paf")):
            assert e.interval_scale == "skew_t"
            if repeats > 1:
                parts = [d.estimates[name] for d in fit._repeats]
                v = np.median([p.variance + p._added + (p.psi - e.psi) ** 2 for p in parts])
                assert e.variance == pytest.approx(
                    v * (e.leverage.multiplier if e.leverage else 1.0)
                )
                assert median_covariance([d.estimates for d in fit._repeats], [name])[
                    0, 0
                ] == pytest.approx(v)
            else:
                assert fit.estimates["ey_obs"]._record is not None


@pytest.mark.parametrize("mode", ["ratio", "difference", "incremental"])
def test_mediation_rare(mode):
    from cleverly.data.mediation_data import MediationData
    from cleverly.estimators.mediation import MediationTMLE
    from cleverly.interventions import Incremental

    rng = np.random.default_rng(952)
    n = 2000
    w = rng.binomial(1, 0.5, n)
    a = rng.binomial(1, 0.3, n)
    z = rng.binomial(1, 0.4 + 0.2 * a)
    m = rng.binomial(1, 0.3 + 0.2 * a)
    y = rng.binomial(1, 0.005 + 0.015 * m)
    data = MediationData.from_design(
        pd.DataFrame({"W": w, "A": a, "Z": z, "M": m, "Y": y}).astype(float),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M"],
        confounder="Z",
        family="binomial",
    )
    fit = MediationTMLE(
        **(
            {"functional": "incremental", "interventions": [Incremental(2.0)]}
            if mode == "incremental"
            else {"scale": mode}
        ),
        outcome_learner=_ix(),
        treatment_learner=_lr(),
        intermediate_learner=_ix(),
        mediated_treatment_learner=_ix(),
        mediated_intermediate_learner=_ix(),
        pseudo_learner=make_pipeline(
            PolynomialFeatures(2, interaction_only=True), LinearRegression()
        ),
        n_folds=5,
        random_state=1,
    ).fit(data)
    from cleverly.inference.results import estimate_covariance

    if mode == "ratio":
        from cleverly.estimators._mediation_targeting import _final_relative

        for k, record in enumerate(fit.targeting._records):
            pop = record.population
            targeted = pop.outcome - record.residuals[0]
            h = record.chances[0][:, 0]
            assert not np.allclose(targeted, record.predictions[0][:, 0])
            assert _final_relative(pop.outcome, targeted, h, pop.weights) == pytest.approx(
                fit.targeting.final[f"b[{k}]"], abs=1e-12
            )

    selected = {
        k: v
        for k, v in fit.estimates.items()
        if k.startswith(("iie", "de_ipsi", "ie_ipsi", "te_ipsi"))
    }
    assert len(selected) == (3 if mode == "incremental" else 1)
    for e in selected.values():
        assert e.interval_scale == ("log_skew_t" if mode == "ratio" else "skew_t")
        assert e.ci[0] < e.psi < e.ci[1]
    np.testing.assert_allclose(
        np.diag(estimate_covariance(selected, None)), [e.std_error**2 for e in selected.values()]
    )


def test_leverage():
    from cleverly.inference.influence import LeverageCorrection, with_leverage

    e = with_leverage(_ratio(), LeverageCorrection(20.0, 20.0, 1.0))
    assert e._added > 0
    assert e.std_error**2 == pytest.approx(_ratio().variance * e.leverage.multiplier + e._added)


def test_reference():
    e = _ratio()
    ref = interval_reference(e)
    assert (ref.lower, ref.upper) == pytest.approx(e.ci)
    assert ref.interval_scale == "log_skew_t"


def test_reference_of_a_contrast():
    # A moved end point adds the variance for hidden outcomes once, not twice.
    a, b = _pair().components
    e = smooth_contrast({"a": a, "b": b}, lambda p: p[0] - p[1], ["a", "b"], n=100)
    assert e._added > 0 and e._contrast is not None
    ref = interval_reference(e, psi=e.psi)
    assert (ref.lower, ref.upper) == pytest.approx(e.ci)

    # The two hidden cells contribute 0.0006583829 to the new variance of 0.08**2.
    # The fitted curve gives t = 1.98551737 and a lower-side shift of -0.05596167.
    moved = interval_reference(e, psi=0.33, std_error=0.08)
    assert (moved.lower, moved.upper) == pytest.approx((0.15848681, 0.49681162))


def test_reference_of_a_median_with_pooled_variance() -> None:
    from cleverly.inference.influence import median_estimates

    a, b = _pair().components
    e = smooth_contrast({"a": a, "b": b}, lambda p: p[0] - p[1], ["a", "b"], n=100)
    median = median_estimates([{"x": e} for _ in range(3)])["x"]
    ref = interval_reference(median, std_error=median.std_error)
    assert ref.std_error**2 == pytest.approx(0.0034478783)
    assert (ref.lower, ref.upper) == pytest.approx(median.ci)
    with pytest.raises(ValueError, match="components"):
        interval_reference(median, components=(a, b))


def test_inversion():
    e = _ratio()
    a, b = _pair().components
    inv = _ratio(replace(_pair(), components=(b, a)))
    assert inv.ci == pytest.approx(1 / np.array(e.ci[::-1]))
    for null in (0.5, 1.0, 3.0):
        test = e.wald_test(null)
        assert np.sign(test.statistic) == np.sign(e.psi - null)
        left = right = e.psi
        for level in (0.5, 0.8, 0.9, 0.95, 0.99):
            ref = interval_reference(e, level=level)
            assert ref.lower <= left <= right <= ref.upper
            left, right = ref.lower, ref.upper
            assert (test.pvalue < 1 - level) == (not ref.lower <= null <= ref.upper)
    assert e.reads_skew_t


def test_maps():
    a, b = _pair().components

    def smooth(**kw):
        return smooth_contrast({"a": a, "b": b}, lambda x: x[0] / x[1], ["a", "b"], n=100, **kw)

    e = _ratio()
    for q in (
        smooth(scale="ratio"),
        smooth(transform=Transform.log()),
        transform_estimate(smooth(), Transform.log()),
    ):
        assert q.interval_scale == "log_skew_t"
        assert q._added == pytest.approx(e._added, rel=1e-7)
        assert q.ci == pytest.approx(e.ci, rel=1e-7)


def test_shared():
    a = np.arange(100) % 2
    r = _record(a, np.zeros(100), 0.8)
    assert hidden_variance(r, r, 0.05, slopes=(5.0, -10.0)) == pytest.approx(
        (4**2 + 1) * ((1 - 0.025**0.02) / norm.isf(0.025)) ** 2
    )


def test_containment():
    e = _ratio()
    for v in np.linspace(0.0001, 1, 2000):
        d = replace(e, variance=v)
        lo, hi = d.ci
        assert lo <= np.exp(e.inference_value - norm.isf(0.025) * np.sqrt(v)) * (1 + 1e-12)
        assert hi >= np.exp(e.inference_value + norm.isf(0.025) * np.sqrt(v)) * (1 - 1e-12)


def test_containment_with_flag():
    e = _ratio(_two(1.4))
    for factor in np.linspace(1.01, 1.6, 2000):
        v = e._hidden / (factor**2 - 1)
        d = replace(e, variance=v)
        assert bool(d._flag) == (factor > 1.3)
        assert d.support.label == e.support.label
        radius = norm.isf(0.025) * np.sqrt(v)
        lo, hi = d.ci
        assert lo <= np.exp(e.inference_value - radius) * (1 + 1e-12)
        assert hi >= np.exp(e.inference_value + radius) * (1 - 1e-12)


def test_incompatible():
    a, b = _pair().components
    r = b._record
    b = replace(b, _record=replace(r, population=replace(r.population, target=(2, None))))
    e = _ratio(replace(_pair(), components=(a, b)))
    assert e.reads_skew_t and not e._added and e.support.label == "experimental"


def test_flag():
    e = _ratio(_two(1.4))
    assert e._hidden > 0
    for f in (1.299, 1.301):
        q = replace(e, variance=e._hidden / (f * f - 1))
        assert bool(q._added) == bool(q._flag) == (f > 1.3)


def pair(seed):
    rng = np.random.default_rng(seed)
    n = 60
    y = rng.binomial(1, 0.1, n).astype(float)
    y[:4] = 1

    def node():
        a = rng.binomial(1, 0.5, n)
        raw = rng.choice([0.001, 0.02, 0.3, 0.9], n)
        g = np.clip(raw, 0.05, 0.95)
        q = rng.choice([0.1, 0.3, 0.5], n)
        return [
            _record(
                a,
                y,
                rng.choice([0.0, 0.1, 0.5, 0.7, 1.0], n),
                q=q,
                g=g,
                residual=rng.normal(0, 0.03, n),
                raw=np.column_stack([1 - raw, raw]),
            )
            for _ in range(2)
        ]

    def join(x, z):
        last = replace(z.population.nodes[0], active=np.arange(n) >= 4)
        return replace(
            x,
            population=replace(x.population, nodes=(*x.population.nodes, last)),
            chances=x.chances + z.chances,
            residuals=x.residuals + z.residuals,
            predictions=x.predictions + z.predictions,
        )

    return tuple(join(x, z) for x, z in zip(node(), node(), strict=True))


@pytest.mark.parametrize(
    "seed,expected",
    [
        (0, 3.5374291357068124),
        (1, 38.70963599803236),
        (6, 67.18105761275305),
        (9, 13.456895727911233),
        (10, 12.60635237384815),
    ],
)
def test_stopped_paths(seed, expected):
    # Independent enumeration of both readings, with the first four events at visit one.
    a, b = pair(seed)
    assert hidden_variance(a, b, 0.05, (3.0, -1.0)) == pytest.approx(expected, rel=1e-12)
    assert hidden_variance(b, a, 0.05, (-1.0, 3.0)) == pytest.approx(expected, rel=1e-12)


def test_factor_and_paths():
    from tests.unit.test_correlated_contrast_interval import _paths
    from tests.unit.test_separable_contrast_variance import _trial_records

    assert hidden_variance(*_trial_records()[:2], 0.05, (3.0, -1.0)) == pytest.approx(
        0.0007016084628119155
    )
    assert hidden_variance(
        _paths((0.8, 0.2)), _paths((0.4, 0.4)), 0.05, (3.0, -1.0)
    ) == pytest.approx(0.0007344553338493883)


def test_empty_shared():
    n = 10000
    a = np.ones(n, int)
    t = np.zeros(n, int)
    t[2200::2] = 1
    y = np.zeros(n)
    y[200:210] = 1
    y[2200:2300] = 1
    a[200:2200] = np.arange(2000) % 4 == 0
    a[200:240] = np.arange(40) % 4 == 0
    y[200:240] = a[200:240]
    x = _record(a, y, 1.0)

    def plan(value):
        p = np.repeat([1.0, 0.0, value], [200, 2000, 7800])
        last = _record(t, y, p)
        return replace(
            x,
            population=replace(x.population, nodes=x.population.nodes + last.population.nodes),
            chances=x.chances + last.chances,
            predictions=x.predictions + last.predictions,
            residuals=x.residuals + last.residuals,
        )

    # The shared treated level has mass .02 times the common path weight two.
    slope = 0.757 / 0.04
    assert hidden_variance(plan(1.0), plan(0.0), 0.05, (1.0 + slope, -1.0)) == pytest.approx(
        (0.757 / norm.isf(0.025)) ** 2
    )


def test_identical_and_flat():
    a, b = _pair().components
    a = replace(a, influence_curve=np.zeros(100), variance=0.0)
    b = replace(b, psi=a.psi, influence_curve=np.zeros(100), variance=0.0)
    same = _ratio(replace(_pair(), components=(a, replace(b, _record=a._record))))
    assert same.ci == (1.0, 1.0) and same._added == 0.0
    assert (
        same.support.label == "experimental"
        and same._contrast.reason in same.support.reason
        and same._contrast.reason
    )
    flat = _ratio(replace(_pair(), components=(a, b)))
    assert flat._added > 0 and flat.acceleration == 0 and flat.effective_df == 99


def test_supplement_max():
    from cleverly.inference.node_variance import NodeLoadings, NodeVariance

    e = _ratio()
    for size in (0.5, 2.0):
        part = size * e._added
        w = np.full((100, 1, 1), np.sqrt(100 * part))
        node = NodeVariance(
            NodeLoadings(("a",), w, (1,), False, 100, (), decision=w / 2), np.ones(1), e.variance
        )
        q = replace(e, node=node, variance=e.variance + part)
        assert q.std_error**2 == pytest.approx(e.variance + max(part, e._added))


def test_references():
    from scipy.stats import t

    e = _ratio()
    for q in (
        replace(e, reference_df=15.0),
        replace(e, curve_t_reference=True),
        replace(e, n_clusters=10),
    ):
        assert not q._added and q.interval_scale == "log"
        critical = (
            norm.isf(0.025)
            if q.n_clusters == 10
            else t.isf(0.025, 15.0 if q.reference_df else q.effective_df)
        )
        assert q.ci == pytest.approx(
            np.exp(e.inference_value + np.array([-1, 1]) * critical * np.sqrt(e.variance))
        )
    from cleverly.inference.policy import PolicyCovariance, PolicyVariance

    v = e.variance * 4
    policy = PolicyVariance(PolicyCovariance(("a",), np.array([[v]])), np.ones(1), e.variance, v)
    q = replace(e, policy=policy, variance=v)
    plain = np.log(interval_reference(e, margin=0.02).lower)
    assert plain == pytest.approx(np.log(e.ci[0]) - 0.02)
    ref = interval_reference(q, margin=0.02)
    assert np.log(ref.upper) == pytest.approx(
        max(np.log(e.ci[1]) + 0.02, e.inference_value + norm.isf(0.025) * np.sqrt(v) + 0.02)
    )
    assert np.log(ref.lower) == pytest.approx(
        min(plain, e.inference_value - norm.isf(0.025) * np.sqrt(v) - 0.02)
    )


def test_negative_map():
    a, b = _pair().components
    minus = Transform("negative", lambda x: -x, lambda x: -x, lambda x: -1.0)
    e = smooth_contrast(
        {"a": a, "b": b}, lambda x: x[0] - x[1] + 0.28, ["a", "b"], n=100, transform=minus
    )
    assert e.psi == pytest.approx(0.8)
    assert e.wald_test(0.5).statistic > 0 and e.ci[1] > e.ci[0]
    assert e.interval_scale == "negative_skew_t"


def test_natural_credit():
    from cleverly.inference._hidden import observed_variance

    # One event contributes -.8 or -4.16. Missing rows add mass but no credit.
    n = 100
    a = np.zeros(n, int)
    y = np.full(n, np.nan)
    y[0] = 1.0
    one = _record(a, y, 0.0, g=np.full(n, 0.6), residual=np.full(n, 0.8))
    g = np.tile([0.8, 0.2], (n, 1))
    other = replace(one, chances=(g,), response=np.full_like(g, 0.5), residuals=(np.full(n, 0.6),))
    for slopes, credit in [((-1.0, 1.0), -0.8), ((-4.0, 3.2), -4.16)]:
        ref, obs = slopes
        expected = (
            (0.975 * (ref + 0.8 * obs) / norm.isf(0.025)) ** 2
            - (credit / n) ** 2
            + (0.2 * obs / norm.isf(0.025)) ** 2
        )
        assert observed_variance(one, other, 0.05, slopes) == pytest.approx(expected, rel=1e-12)
    g = np.tile([0.98, 0.02], (n, 1))
    arm = _record(np.ones(n, int), y, 0.0, g=np.full(n, 0.05))
    natural = replace(arm, chances=(g,), response=np.ones_like(g), residuals=(np.full(n, 0.6),))
    expected = (
        (0.02 / norm.isf(0.025)) ** 2 + (0.975 * 0.02 / norm.isf(0.025)) ** 2 - (0.6 / n) ** 2
    )
    assert observed_variance(arm, natural, 0.05, (-1.0, 1.0)) == pytest.approx(expected)


@pytest.mark.parametrize("gamma,value", [(2.0, 1.0), (-2.0, 0.0), (-1.0, 1.0)])
def test_exact_change(gamma, value):
    from cleverly.inference._hidden import _reach, observed_variance
    from cleverly.sensitivity._tilt_targeting import tilt_slope, tilted_regression

    n = 100
    y = np.full(n, np.nan)
    y[:2] = value
    a = np.ones(n, int)
    arm = _record(a, y, 0.0)
    g = np.tile([0.6, 0.4], (n, 1))
    pi = np.full_like(g, 0.01)
    q = np.full_like(g, 0.99 if value else 0.01)
    shifts = np.full(2, gamma)
    k = tilt_slope(q, pi, shifts)

    def m(u):
        return tilted_regression(u, pi, shifts)

    np.testing.assert_allclose(k, (m(q + 1e-6) - m(q - 1e-6)) / 2e-6, rtol=1e-7)
    other = replace(arm, chances=(g,), response=pi, kappa=k, tilt=shifts)

    # Check both previous reaches separately before adding the two-solve movement.
    def reaches(outcomes, endpoint):
        base = np.full(n, 0.4)
        return _reach(
            np.ones(n),
            base * k[:, 0],
            outcomes,
            0.05,
            exact=(base, pi[:, 0], gamma) if endpoint else None,
        )

    linear, exact = [
        sum(
            (max(reaches(rows, False), reaches(rows, flag)) / n / norm.isf(0.025)) ** 2
            for rows in (np.full(n, np.nan), y)
        )
        for flag in (False, True)
    ]
    surface = m(q)[:, 0]
    mean = surface.mean()
    actual = observed_variance(
        arm,
        other,
        0.05,
        (-1.0, 1.0),
        ratio=((n, mean, mean, surface, surface),),
        response_pair=(pi[:, 0], pi[:, 1]),
        fraction=False,
    )
    assert actual >= exact - 1e-12
    risk = 1 - np.sqrt(0.025)
    change = abs(m(np.full_like(q, value + (1 - 2 * value) * risk))[0, 0] - value)
    slope = k[0, 0]
    assert linear == pytest.approx((0.4 / norm.isf(0.025)) ** 2 * (slope**2 + (risk * slope) ** 2))
    assert exact == pytest.approx(
        (0.4 / norm.isf(0.025)) ** 2 * (max(1.0, slope) ** 2 + max(change, risk * slope) ** 2)
    )
    assert (np.sqrt(exact) > 1.1 * np.sqrt(linear)) == (abs(gamma) == 2.0)


@pytest.mark.parametrize("repeats", [1, 3])
def test_package_maps(repeats):
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_hidden_variance_refits import _point_fit

    _, fit = _point_fit(repeats)
    keys = ["ey_regime[rare]", "ey_regime[always 0]"]

    def ratio(x):
        return x[0] / x[1]

    def gradient(x):
        return np.array([1.0 / x[1], -x[0] / x[1] ** 2])

    expected = fit.ratio(*keys)
    for e in (
        fit.contrast(ratio, keys, scale="ratio", gradient=gradient),
        fit.contrast(ratio, keys, transform=Transform.log(), gradient=gradient),
        loads(dumps(fit)).ratio(*keys),
    ):
        np.testing.assert_allclose(
            [*e.ci, e.std_error, e.wald_test(1.0).pvalue],
            [*expected.ci, expected.std_error, expected.pvalue],
            rtol=1e-12,
        )
        assert e.reads_skew_t


def test_attributable_band():
    from cleverly.inference.multiplier import simultaneous_bands
    from cleverly.inference.results import estimate_covariance
    from tests.unit.test_missingness_tilt_targeted import CONSTRUCTIONS, _fit

    fit = _fit(**CONSTRUCTIONS["natural course"])
    items = fit.estimates
    assert items["par"]._added > 0 and items["paf"]._added > 0
    plain = {k: replace(e, _contrast=None) for k, e in items.items()}
    a, b = (simultaneous_bands(x, random_state=4, band_scale="identity") for x in (items, plain))
    assert a.critical_value == b.critical_value
    for k, e in items.items():
        assert a.bands[k] == pytest.approx(
            e.psi + np.array([-1, 1]) * a.critical_value * e.std_error
        )
    np.testing.assert_allclose(
        np.diag(estimate_covariance(items, None)), [e.std_error**2 for e in items.values()]
    )


def test_regimens():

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
    assert fit.ratio("ey_regimen[one]", "ey_regimen[zero]").reads_skew_t


def test_median_complete():
    from cleverly.inference.influence import median_estimates

    e = _ratio()
    draws = [
        {
            "r": replace(
                e, variance=v, log_psi=np.log(x), psi=x, _contrast=replace(e._contrast, bound=t)
            )
        }
        for x, v, t in ((0.2, 0.01, 0.10), (0.4, 0.04, 0.03), (0.45, 0.05, 0.01))
    ]
    expected = np.median([0.11 + np.log(0.5) ** 2, 0.07, 0.06 + np.log(0.45 / 0.4) ** 2])
    m = median_estimates(draws)["r"]
    assert m.variance == pytest.approx(expected) and m._added == 0 and m._contrast is None
    assert median_covariance(draws, ["r"])[0, 0] == pytest.approx(expected)
    assert m.variance_source == "split_hidden_variance"


@pytest.mark.parametrize("repeats", [1, 3])
def test_derived(repeats):
    fit = _paf(repeats=repeats)
    keys = [k for k in fit.estimates if k.startswith(("paf", "par"))]
    c = fit.contrast(lambda x: x[0] + x[1], keys)
    assert not c._added and not c.reads_skew_t and c.support.label == "experimental"
    assert "derived estimates" in c._inherited_flag


def test_tilt_by_gamma():
    from cleverly.sensitivity.missingness import missingness_tilt

    rng = np.random.default_rng(813)
    n = 2000
    w = rng.binomial(1, 0.25, n)
    a = rng.binomial(1, 0.4, n)
    sparse = (w * a) == 1
    r = rng.binomial(1, 0.9, n)
    r[sparse] = 0
    r[np.flatnonzero(sparse)[:2]] = 1
    y = np.where(r, np.where(sparse, 1, rng.binomial(1, 0.05, n)), np.nan)
    fit = (
        TMLE(
            outcome_learner=_ix(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=False,
            simultaneous=False,
            random_state=1,
            estimands=("par", "paf"),
        )
        .fit(
            pd.DataFrame({"Y": y, "A": a, "W": w, "R": r}),
            delta="R",
            outcome="Y",
            treatment="A",
            covariates=["W"],
        )
        .single()
    )
    from unittest.mock import patch

    from cleverly.inference.results import attributable
    from cleverly.sensitivity._tilt_targeting import solve_tilt, tilt_slope
    from cleverly.sensitivity.missingness import _targeted_tilt, _tilt_targets

    solves = []

    def capture(*args, **kwargs):
        result = solve_tilt(*args, **kwargs)
        solves.append(result)
        return result

    with (
        patch("cleverly.sensitivity._tilt_targeting.solve_tilt", capture),
        patch("cleverly.inference.results.attributable", wraps=attributable) as add,
    ):
        estimates = _targeted_tilt(
            fit, list(_tilt_targets(fit).values()), 2.0, {0.0: 1.0, 1.0: 1.0}
        )
        natural, arm = solves
        ix = (np.arange(n), a)
        for args, kwargs in add.call_args_list:
            e, one, other, _, _ = args
            pb, po = kwargs["response_pair"]
            np.testing.assert_array_equal(pb, arm.mechanism[:, 0])
            np.testing.assert_array_equal(po, natural.mechanism[ix])
            for reported, surface in zip(args[3:], kwargs["surfaces"], strict=True):
                np.testing.assert_allclose(
                    reported,
                    np.average(surface, weights=one.population.weights),
                    atol=1e-10,
                    rtol=1e-9,
                )
            np.testing.assert_allclose(
                other.kappa, tilt_slope(arm.outcome, arm.mechanism, np.full(2, 2.0)), rtol=1e-12
            )
            np.testing.assert_allclose(one.residuals[0], np.where(r, y - arm.outcome[ix], 0.0))
            np.testing.assert_allclose(
                other.residuals[0], np.where(r, y - natural.outcome[ix], 0.0)
            )
            assert estimates[e.name]._added > 0
            assert estimates[e.name]._added != fit[e.name]._added
        assert add.call_count == 2
    for key in fit.estimates:
        before = fit[key].ci
        tilt = missingness_tilt(fit, [-1.0, 0.0, 2.0], estimands=[key])
        assert tilt.column("interval_status")[-1] == (
            "targeted" if key == "par" else "targeted_descriptive"
        )
        assert np.isfinite(tilt.column("psi")).all()
        np.testing.assert_allclose(
            [tilt.column(k)[-1] for k in ("ci_lower", "ci_upper")], estimates[key].ci
        )
        assert np.isfinite(tilt.column("ci_lower")[0])
        assert "Few responders" not in " ".join(str(tilt.summary()).split())
        assert before == fit[key].ci


def test_saved_and_bootstrap():
    from tests.unit.test_hidden_variance_refits import _point_fit

    model, fit = _point_fit(bootstrap=4)
    keys = ["ey_regime[rare]", "ey_regime[always 0]"]
    e = fit.ratio(*keys)
    assert e._added > 0 and e.bootstrap.diagnostic
    replay, _ = model.retarget(fit.data, fit.nuisance, estimands=fit.config.estimands)
    r = ratio_contrast(replay, *keys, n=e.n, name=e.name)
    assert r._added == pytest.approx(e._added)
    np.testing.assert_allclose(r.influence_curve, e.influence_curve)
    assert e.summary() and e.wald_test().summary()
    from cleverly.sensitivity.evalue import _evalue_for_limit
    from cleverly.validation.refute import _z_clause

    test = e.wald_test()
    clause = _z_clause(e, test, test.statistic, unit="ratio", reference="1")
    assert "asymmetric interval" in clause
    assert f"{e.inference_value / e.std_error:+.3g} ratio from 1" in clause
    assert abs(test.statistic) == pytest.approx(norm.isf(test.pvalue / 2))
    assert (test.pvalue < e.alpha) == (not e.ci[0] <= 1 <= e.ci[1])
    from cleverly.sensitivity.evalue import _evalue_from_selection, _EValueSelection

    value = _evalue_from_selection(
        replace(fit, estimates={"rr": e}), _EValueSelection("rr", "reported_rr")
    )
    assert value.limit == pytest.approx(
        _evalue_for_limit(e.ci[0] if e.psi > 1 else e.ci[1], above_null=e.psi > 1)
    )


def test_skew_sign():
    a, b = _pair().components
    cur = np.zeros(100)
    cur[:3] = 1
    cur -= cur.mean()
    e = _ratio(
        replace(
            _pair(), components=(replace(a, influence_curve=cur), replace(b, influence_curve=-cur))
        )
    )
    assert e.acceleration > 0
    assert np.log(e.ci[1] / e.psi) > np.log(e.psi / e.ci[0])


def test_orders():
    from tests.unit.test_correlated_contrast_interval import test_both_orders

    test_both_orders()
    # Reverse which tail is event-free. The unbounded order now reveals it.
    a = np.zeros(1100, int)
    a[:24] = 1
    a[-2:] = 1
    y = np.zeros(1100)
    y[:3] = 1
    y[30] = 1
    mass = np.repeat([1.0, 0.2], [600, 500])
    raw = np.repeat([0.04, 0.004], [600, 500])
    x, z = (
        _record(a, y, p, g=np.full(1100, 0.05), raw=np.column_stack((1 - raw, raw)))
        for p in (mass, 0.0)
    )
    expected = (100 * (1 - np.sqrt(0.025)) / 1100 / norm.isf(0.025)) ** 2
    assert hidden_variance(x, z, 0.05) == pytest.approx(expected)


def test_complete_transform():
    from cleverly.inference.influence import median_estimates

    e = _ratio()
    a, b = _pair().components
    d = smooth_contrast({"a": a, "b": b}, lambda x: x[0] / x[1], ["a", "b"], n=100)
    assert transform_estimate(d, Transform.log()).std_error == pytest.approx(e.std_error)
    values = [0.25, 0.5, 0.75]
    draws = [
        replace(
            d,
            psi=x,
            influence_curve=d.influence_curve * x,
            _contrast=replace(d._contrast, bound=0.01 * x * x),
        )
        for x in values
    ]
    mapped = [transform_estimate(x, Transform.log()) for x in draws]
    assert [x._added for x in mapped] == pytest.approx([0.01] * 3)
    before = median_estimates([{"r": x} for x in mapped])["r"]
    median = median_estimates([{"r": x} for x in draws])["r"]
    late_variance = median.variance / median.psi**2
    assert before.variance != pytest.approx(late_variance)
    assert before._contrast is None
    assert before.variance_source == "split_hidden_variance"
    with pytest.raises(ValueError):
        transform_estimate(median, Transform.log())


def test_transform_refuses_a_plain_median():
    from cleverly.inference.influence import median_estimates

    arm = _pair().components[0]
    median = median_estimates([{"x": replace(arm, psi=p)} for p in (0.3, 0.4, 0.7)])["x"]
    assert median.variance > arm.variance
    with pytest.raises(ValueError):
        transform_estimate(median, Transform.log())


def test_transform_refuses_log_then_logit():
    arm = replace(_pair().components[0], psi=0.435)
    direct = transform_estimate(arm, Transform.logit())
    assert direct.variance == pytest.approx(arm.variance / (arm.psi * (1 - arm.psi)) ** 2)
    logged = transform_estimate(arm, Transform.log())
    with pytest.raises(ValueError):
        transform_estimate(logged, Transform.logit())


@pytest.mark.parametrize("role", ["plain", "weights", "cluster", "strata"])
@pytest.mark.parametrize("missing", [False, True])
def test_attributable_second_paths(role, missing):
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    frame = _frame(n=800)
    frame["weight"] = 1.0 + frame.W2
    frame["group"] = np.arange(len(frame)) // 4
    if not missing:
        frame = frame.dropna().reset_index(drop=True)
    options = {
        "plain": {},
        "weights": {"weights": "weight"},
        "cluster": {"id": "group"},
        "strata": {"strata": "W2"},
    }[role]
    names = ("ey0", "ey_obs", "par", "paf")
    model = _estimator(names, cross_fit=False, n_bootstrap=3)
    fit = model.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1", "W2"],
        delta="Delta" if missing else None,
        **options,
    ).single()
    saved = loads(dumps(fit))
    replay, _ = model.retarget(fit.data, fit.nuisance, estimands=names)
    for k, e in fit.estimates.items():
        if not k.startswith(("par", "paf")):
            continue
        assert e.bootstrap is not None
        assert e.reads_skew_t == (role != "cluster")
        assert e._contrast is not None
        assert e._contrast.grouped == (role == "cluster")
        for q in (saved[k], replay[k]):
            assert q.interval_scale == e.interval_scale
            assert q._added == pytest.approx(e._added)
            np.testing.assert_allclose(q.influence_curve, e.influence_curve)
        assert saved[k].ci == e.ci
        assert saved[k].support.label == e.support.label
    if missing:
        from cleverly.sensitivity.missingness import missingness_tilt

        grid = [-1.0, 0.0, 1.0]
        a, b = (missingness_tilt(f, grid).to_frame() for f in (fit, saved))
        pd.testing.assert_frame_equal(a, b)


def test_adaptive_attributable():
    from tests.unit.test_adaptive_iptw_truncation import (
        _natural_course,
        make_missing_outcome_binary,
    )

    fit = _natural_course(
        make_missing_outcome_binary(400, seed=4)[0], ("ey_obs", "ey0", "par", "paf")
    )
    for name in ("par", "paf"):
        assert fit[name]._contrast is not None and fit[name].reads_skew_t
    assert fit["ey_obs"]._record.response is not None
    assert fit["ey0"]._record is not None


def test_no_added_part_on_repeated_ratio_still_uses_skew():
    from cleverly.inference.influence import median_estimates

    e = _ratio()
    parts = [{"r": replace(e, _contrast=replace(e._contrast, bound=0.0))} for _ in range(3)]
    q = median_estimates(parts)["r"]
    assert q.interval_scale == "log_skew_t" and q._contrast is None
    assert q.variance_source == "influence_curve"


@pytest.mark.parametrize(
    "row,one,zero",
    [
        ("G31.survival", "risk_regimen[arm0 @ t=1]", "risk_regimen[arm0 @ t=2]"),
        ("G63.held.mtp", "risk_regimen[up @ t=1]", "risk_regimen[natural @ t=1]"),
        ("G49.in_sample", "cif_regimen[sep10, relapse @ t=2]", "cif_regimen[sep01, relapse @ t=2]"),
        ("G49.in_sample", "cif_regimen[sep10, relapse @ t=2]", "cif_regimen[a0, relapse @ t=2]"),
        ("mediation", "ey_med_ipsi[odds x0.5]", "ey_med_ipsi[odds x2]"),
    ],
)
def test_ratio_builders(row, one, zero):
    from tests.unit.test_measured_targets import _fit
    from tests.unit.test_mediation_incremental import _cached

    f = _cached("with_z") if row == "mediation" else _fit(row)
    a, b = f[one], f[zero]
    e = f.ratio(one, zero)
    assert e.interval_scale == "log_skew_t"
    expected = hidden_variance(a._record, b._record, e.alpha, (1 / a.psi, -1 / b.psi))
    if row == "G31.survival":
        assert expected == 0 and not a._record.compatible(b._record)
    else:
        assert e._contrast.decisions == 1
    assert e._added == pytest.approx(expected)
    if row == "G63.held.mtp":
        assert expected == pytest.approx(0.039286631268740574, rel=1e-5)


def test_no_record():
    a, b = _pair().components
    e = ratio_contrast(
        {"a": replace(a, _record=None), "b": replace(b, _record=None)}, "a", "b", n=100, name="q"
    )
    assert e.interval_scale == "log" and e.support.label == "experimental"
    assert "Missing policy records" in e.support.reason
    assert not e._added


def test_no_record_reaches_the_record_beneath_the_target_check():
    """An unchecked overlap is a condition of the fit, so the row's own record carries it."""
    from cleverly._support import Support, before_target_check

    row = Support("supported", "Row G01 covers this configuration.", row="G01")
    a, b = (replace(item, _record=None, support=row) for item in _pair().components)
    means = {"a": a, "b": b}
    support = ratio_contrast(means, "a", "b", n=100, name="q").support
    beneath = before_target_check(support)
    assert beneath is not support
    for record in (support, beneath):
        assert record.label == "experimental"
        assert "Missing policy records" in record.reason


def test_two_values_are_shown():
    from cleverly.inference._hidden import observed_variance

    g = np.tile([0.6, 0.4], (100, 1))
    a = np.arange(100) % 2
    y = np.full(100, np.nan)
    y[:4] = [0.0, 0.0, 1.0, 1.0]
    one = _record(a, y, 0.0)
    other = replace(
        one,
        chances=(g,),
        response=np.full_like(g, 0.01),
        kappa=np.full_like(g, 0.2),
        tilt=np.full(2, 2.0),
    )
    u = np.full(100, 0.5)
    assert (
        observed_variance(
            one,
            other,
            0.05,
            (-1.0, 1.0),
            ratio=((100, 0.5, 0.5, u, u),),
            response_pair=(u, u),
            fraction=False,
        )
        == 0
    )


@pytest.mark.parametrize("route", ["stochastic", "tilt", "modified", "fold"])
def test_point_policy_builders(route):
    from cleverly.interventions import Incremental, ModifiedPolicy, Rule, Stochastic

    rng = np.random.default_rng(334)
    n = 1200
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n)
    data = pd.DataFrame({"W": w, "A": a, "Y": rng.binomial(1, 0.15 + 0.1 * a)})
    if route == "stochastic":
        options = {
            "interventions": [
                Stochastic(
                    lambda h: np.full((len(h["W"]), 2), 0.5), name="coin", density_kind="known"
                ),
                Rule(lambda h: (h["W"] > 0).astype(float), name="rule", rule_kind="known"),
            ]
        }
    elif route == "tilt":
        options = {"incremental": [Incremental(1.0), Incremental(2.0)]}
    else:
        options = {
            "policies": [
                ModifiedPolicy("stay", apply=lambda a, h: a, policy_kind="known"),
                ModifiedPolicy("up", apply=lambda a, h: np.ones_like(a), policy_kind="known"),
            ]
        }
    fit = (
        TMLE(
            outcome_learner=_lr(),
            treatment_learner=_lr(),
            cross_fit=route == "fold",
            cv_evaluation=route == "fold",
            simultaneous=False,
            random_state=0,
            estimands=None,
            **options,
        )
        .fit(data, outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    names = [k for k, v in fit.estimates.items() if v.scale == "level" and v._record is not None]
    assert len(names) == 2
    one, zero = (fit[k] for k in names)
    expected = hidden_variance(one._record, zero._record, 0.05, (1 / one.psi, -1 / zero.psi))
    e = fit.ratio(*names)
    assert e.interval_scale == "log_skew_t"
    assert e._added == pytest.approx(expected)


def test_multi_decision_median():
    from cleverly.inference.influence import median_estimates

    e = _ratio(_two(1.4))
    for factors in ((1.2, 1.31, 1.35), (1.2, 1.25, 1.35)):
        parts = [replace(e, variance=e._hidden / (f**2 - 1)) for f in factors]
        m = median_estimates([{"r": p} for p in parts])["r"]
        assert not m._added and m._split_added
        assert m.variance == pytest.approx(
            np.median([p.variance + p._added for p in parts]), rel=1e-10
        )
        assert m._split_base == np.median([p.variance for p in parts])
        assert bool(m._flag) == (np.median(factors) > 1.3)
        assert m.reads_skew_t


def test_attributable_scale_and_direction(independent_noise):
    from unittest.mock import patch

    from cleverly.inference import results
    from tests.unit.test_missingness_tilt_targeted import CONSTRUCTIONS, _fit

    with patch.object(results, "attributable", wraps=results.attributable) as calls:
        fit = _fit(**CONSTRUCTIONS["natural course"])
    ratio = fit.ratio("ey0", "ey_obs")
    fraction = fit["paf"]
    assert ratio.acceleration == pytest.approx(-fraction.acceleration)
    _check_fraction(calls, fraction, independent_noise)
    assert ratio.ci == pytest.approx((0.725323592892592, 1.003614095599405))
    assert fraction.ci == pytest.approx(
        (0.006581237561576497, 0.2870391981002469)
        if independent_noise
        else (0.00816993861030546, 0.2854366482555612)
    )
    for e in (fraction, fit["par"]):
        assert e.ci == pytest.approx(
            skew_widened_ci(
                e.psi,
                np.sqrt(e.variance + e._added),
                e.alpha,
                df=e.effective_df,
                acceleration=e.acceleration,
            )
        )

    from tests.unit.test_attributable_mar_stack import _estimator, _frame

    larger = (
        _estimator(("ey0", "ey_obs", "par", "paf"), cross_fit=False)
        .fit(_frame(n=4000), outcome="Y", treatment="A", covariates=("W1", "W2"), delta="Delta")
        .single()
    )
    assert larger.ratio("ey0", "ey_obs").ci[1] < 1 and larger["paf"].ci[0] > 0


def test_repeated_tilt_median():
    from cleverly.inference.influence import median_estimates

    fit = _paf()
    for name in ("par", "paf"):
        e = fit[name]
        for factors, hide in [
            ((1, 1, 1), False),
            ((1, 1, 2), False),
            ((2, 1, 2), True),
            ((2, 2, 2), True),
            ((1, 1.15), False),
            ((1, 1.25), True),
        ]:
            draws = []
            for i, factor in enumerate(factors, 1):
                v, a = i * 0.01, i**2 * 0.003
                b = factor**2 * (v + a) - v
                draws.append(
                    {
                        name: replace(
                            e,
                            variance=v,
                            leverage=None,
                            _contrast=replace(e._contrast, bound=b),
                        )
                    }
                )
            assert (np.median(factors) > 1.1) == hide
            expected = np.median([d[name].variance + d[name]._added for d in draws])
            combined = median_estimates(draws)[name]
            assert combined.variance == pytest.approx(expected)
            assert np.isfinite(combined.ci).all()


def test_natural_raw_order():
    from cleverly.inference._hidden import observed_variance

    # All bounded weights and predictions tie. Only the raw order isolates
    # the first two treated rows, both events, from the other treated rows.
    raw = np.array([0.001, 0.001, 0.05, 0.05, 0.05, 0.05])
    arm = _record(
        np.array([1, 1, 1, 1, 0, 0]),
        np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        0.0,
        g=np.full(6, 0.05),
        raw=np.column_stack([1 - raw, raw]),
    )
    g = np.tile([0.95, 0.05], (6, 1))
    natural = replace(arm, chances=(g,), response=np.ones_like(g))
    reach = (1 - np.sqrt(0.025)) * 2 * 0.05
    expected = (reach / 6 / norm.isf(0.025)) ** 2
    assert observed_variance(arm, natural, 0.05, (-1.0, 1.0)) == pytest.approx(expected)


def test_stratum_variance_weights():
    from cleverly.inference.influence import _PolicyInterval

    e = _ratio()
    parts = [replace(e, _contrast=replace(e._contrast, bound=x)) for x in (0.1, 0.3)]
    mixed = _PolicyInterval.mixture(parts, [0.25, 0.75])
    expected = 0.25**2 * 0.1 + 0.75**2 * 0.3
    assert mixed.bound == pytest.approx(expected)
    assert _PolicyInterval.mixture(parts, [0.5, 0.5]).bound == pytest.approx(0.1)


@pytest.mark.parametrize("empty", [False, True])
def test_fold_attributable(empty):
    from cleverly.estimators.tmle import _average_over_folds
    from cleverly.inference.results import attributable

    fit = _paf()
    folds = []
    # Each fold has one outcome value per arm. The two pooled arms have
    # both values unless nobody took treatment. Slopes differ in that case.
    for i in range(2):
        taken = np.zeros(100, int) if empty else np.arange(100) % 2
        y = np.arange(100, dtype=float) % 2 if empty else np.full(100, float(i))
        arm = _record(taken, y, 0.0)
        g = np.full((100, 2), 0.5)
        natural = replace(arm, chances=(g,), response=np.ones_like(g))
        mu = 0.25 if empty and i else 0.5
        folds.append(
            {
                name: attributable(
                    replace(
                        fit[name],
                        influence_curve=np.zeros(100),
                        n=100,
                        n_clusters=100,
                        leverage=None,
                    ),
                    arm,
                    natural,
                    mu,
                    mu,
                    fold=True,
                    surfaces=(np.full(100, mu), y) if name == "paf" else None,
                )
                for name in ("par", "paf")
            }
        )
    estimates = _average_over_folds(
        folds,
        ("par", "paf"),
        [np.arange(100), np.arange(100, 200)],
        n=200,
        cluster=None,
        alpha=0.05,
    )
    for name, slope in (("par", 1.0), ("paf", 3.0)):
        expected = (0.5 * slope / norm.isf(0.025)) ** 2 if empty else 0.0
        assert estimates[name]._contrast.bound == pytest.approx(expected)


def _sparse_fraction(law, **options):
    # Fixed review examples, independent of the study streams.
    extra = law in ("empty", "extrap5")
    ref = law == "reference"
    rng = np.random.default_rng(
        [424, 80317, 3, 150, 51]
        if law == "shrink"
        else [399, 77003, 1, 12]
        if law == "extrap5"
        else [424, 5501, 3, 6]
        if extra
        else [399, 77002, 8, 8]
        if ref
        else [399, 77002, 0, 5]
    )
    w = rng.choice(
        2, 2000, p=[0.5, 0.5] if extra else [0.6, 0.4] if law == "shrink" else [0.75, 0.25]
    )
    a = rng.binomial(1, np.full(2000, 0.5 if extra else 0.35 if law == "shrink" else 0.4))
    r = rng.binomial(
        1,
        np.where(
            (w == 1) & (a != int(ref)),
            0.002 if extra else 0.007 if ref else 0.006 if law == "shrink" else 0.01,
            0.9,
        ),
    )
    risks = (
        [[0.01, 0.30], [0.05, 0.01]]
        if extra
        else [[0.05, 0.22], [0.10, 0.10]]
        if ref
        else [[0.025, 0.25], [0.06, 0.015]]
        if law == "shrink"
        else [[0.05, 0.05], [0.05, 0.22]]
    )
    y = rng.binomial(1, np.array(risks)[a, w])
    d = pd.DataFrame({"A": a, "R": r, "Y": np.where(r, y, np.nan), "W": w})

    def learner(c=1e6):
        return make_pipeline(
            PolynomialFeatures(2, interaction_only=True), LogisticRegression(C=c, max_iter=500)
        )

    return (
        TMLE(
            outcome_learner=learner(0.015 if law == "shrink" else 1e6),
            treatment_learner=LogisticRegression(C=1e6, max_iter=500),
            missingness_learner=learner(),
            cross_fit=law == "extrap5",
            n_folds=5,
            simultaneous=False,
            random_state=12 if law == "extrap5" else 150 if law == "shrink" else 1,
            estimands=("par", "paf"),
            **options,
        )
        .fit(d, delta="R", outcome="Y", treatment="A", covariates=["W"])
        .single()
    )


@pytest.mark.parametrize(
    "law,truth",
    [
        ("extrap5", 1 - 0.155 / 0.0925),
        ("empty", 1 - 0.155 / 0.0925),
        ("few", 1 - 0.05 / 0.067),
        ("reference", 1 - 0.0925 / 0.0955),
    ],
)
def test_sparse_fraction(law, truth, independent_noise):
    e = _sparse_fraction(law)["paf"]
    assert e.ci[0] <= truth <= e.ci[1]
    if law == "extrap5":
        assert e.ci[1] - e.ci[0] == pytest.approx(
            2.607433 if independent_noise else 2.229943, abs=5e-7
        )
    if law == "empty":
        assert e.psi == pytest.approx(0.271734, abs=5e-7)
        assert e.ci == pytest.approx(
            (-0.947274, 1.448183) if independent_noise else (-0.797267, 1.303413), abs=5e-7
        )


def test_fraction_opposing_folds():
    from cleverly.inference import _hidden as h

    cuts = h._qualifying_cuts(np.ones(2), np.zeros(2), 0.05, None)
    b = np.array([0.05, 0.12])
    o = np.array([0.15, 0.20])
    g = np.array([0.25, 0.4])
    u = np.array([0.95, 0.2])
    d = b / o - b / (o + g * (1 - np.sqrt(0.025) - u))
    assert d[0] < 0 < d[1]
    assert h._ratio_reach(
        cuts,
        np.arange(2),
        np.ones(2),
        np.zeros(2),
        g,
        1 - u,
        u,
        np.ones(2),
        np.ones(2),
        0.0,
        b,
        o,
        0.05,
    ) == pytest.approx(abs(d.mean()), abs=1e-10, rel=1e-9)


def _enumerated_fraction(arm, natural, B, O, alpha, F, D, iid=None):
    """Enumerate whole prefixes from scratch. No production cut or movement code."""
    from math import fsum, ulp

    pop = arm.population
    node = pop.nodes[0]
    w = pop.weights
    b, c = -1 / O, B / O**2
    variance = 0.0
    for a, G in enumerate(natural.chances[0].T):
        K = node.taken == a
        H = arm.chances[0][:, a]
        U = arm.predictions[0][:, a]
        kappa = 1 if natural.kappa is None else natural.kappa[:, a]
        mass = w * kappa * abs(b * H + c * G)
        left = w * kappa * b * H / node.bounded[:, a]
        right = w * kappa * c / natural.response[:, a]
        seen = (node.taken == a) & np.isfinite(pop.outcome)
        credit = (
            np.sum((left * arm.residuals[0] + right * natural.residuals[0])[seen] ** 2)
            / w.sum() ** 2
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = mass / np.where(G > 0, node.raw[:, a], 1.0)
        reach = 0.0
        for order, only in [(abs(left + right), None), (raw, None), (-U, 0), (U, 1)]:
            rows = sorted(np.flatnonzero(mass > 0), key=lambda i: -order[i])
            for k, i in enumerate(rows, 1):
                if k < len(rows) and np.isclose(order[i], order[rows[k]], atol=0, rtol=1e-9):
                    continue
                cut = np.array(rows[:k])
                y = pop.outcome[cut[seen[cut]]]
                if y.size and (
                    y[0] not in (0, 1) or (y != y[0]).any() or (only is not None and only != y[0])
                ):
                    break
                q = 1 - (alpha / 2) ** (1 / len(y)) if len(y) else 1
                reach = max(reach, q * mass[cut].sum() / w.sum())
                for target in [q if y[0] == 0 else 1 - q] if len(y) else [0.0, 1.0]:
                    v = w[cut] / fsum(w)
                    den = fsum([O, *(-v * K[cut] * D[cut]), *(v * K[cut] * target)])
                    if den > 8 * ulp(max(O, v @ (K[cut] * D[cut]), v @ K[cut] * target)):
                        num = np.clip(B + v @ (H[cut] * (target - F[cut])), 0, 1)
                        delta = abs(B / O - num / den)
                        reach = max(reach, delta)
                        if not len(y) and iid is not None:
                            i0, n0 = iid

                            def radius(x, v, i0=i0, n0=n0):
                                return norm.isf(alpha / 2) * np.sqrt(
                                    np.sum((-i0 / v + x * n0 / v**2) ** 2)
                                )

                            reach = max(
                                reach,
                                np.sqrt(
                                    max(0, (delta + radius(num, den)) ** 2 - radius(B, O) ** 2)
                                ),
                            )
        variance += max(0, (reach / norm.isf(alpha / 2)) ** 2 - credit)
    return variance


def _check_fraction(calls, e, noise=True):
    call = next(c for c in reversed(calls.call_args_list) if c.args[0].scale == "fraction")
    _, arm, natural, B, O = call.args
    F, D = call.kwargs["surfaces"]
    np.testing.assert_allclose(
        np.average([F, D], axis=1, weights=arm.population.weights), [B, O], atol=1e-10, rtol=1e-9
    )
    bound = _enumerated_fraction(
        arm, natural, B, O, e.alpha, F, D, call.kwargs["iid"] if noise else None
    )
    assert e._contrast.bound == pytest.approx(bound, abs=1e-10, rel=1e-9)


@pytest.mark.parametrize("law", ["empty", "reference", "few", "shrink"])
def test_fraction_readers(law):
    from unittest.mock import patch

    from cleverly.estimators.serialize import dumps, loads
    from cleverly.inference import results

    with patch.object(results, "attributable", wraps=results.attributable) as calls:
        fit = _sparse_fraction(law)
    _, arm, natural, _, O = next(
        c.args for c in reversed(calls.call_args_list) if c.args[0].scale == "fraction"
    )
    e = fit["paf"]
    _check_fraction(calls, e)

    if law == "shrink":
        assert e.ci[1] - e.ci[0] == pytest.approx(1.434621, abs=5e-7)
        assert (arm.predictions[0] * natural.chances[0]).sum(axis=1).mean() != pytest.approx(O)
    assert results.estimate_covariance({"paf": e}, None)[0, 0] == pytest.approx(e.std_error**2)
    frame = fit.to_frame().set_index("estimand").loc["paf"]
    assert [frame.ci_lower, frame.ci_upper, frame.p_value, frame.std_err] == pytest.approx(
        [*e.ci, e.pvalue, e.std_error]
    )
    assert e.wald_test(0.0).pvalue == pytest.approx(e.pvalue)
    for other in (loads(dumps(fit))["paf"], _sparse_fraction(law)["paf"]):
        assert other.ci == e.ci and other.pvalue == e.pvalue


@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_fraction_weighted_credit(alpha):
    from cleverly.inference._hidden import observed_variance

    # Three levels, reference 1. Only the first two followers tie at infinite raw order.
    y = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, np.nan])
    a = np.array([2, 2, 2, 1, 1, 0, 0, 2])
    w = np.array([3.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.0, 2.0])
    arm = _record(a, y, 1.0, q=np.full(8, 0.9), w=w, residual=np.full(8, 0.03))
    raw = np.tile([0.25, 0.4, 0.35], (8, 1))
    raw[:2, 2] = 0.0
    node = replace(arm.population.nodes[0], bounded=np.tile([0.2, 0.5, 0.3], (8, 1)), raw=raw)
    arm = replace(
        arm,
        population=replace(arm.population, nodes=(node,)),
        chances=(np.tile([0.0, 1.0, 0.0], (8, 1)),),
        predictions=(np.full((8, 3), 0.9),),
    )
    natural = replace(
        arm,
        chances=(np.tile([0.13, 0.27, 0.60], (8, 1)),),
        response=np.full((8, 3), 0.8),
        residuals=(np.full(8, 0.08),),
        kappa=np.full((8, 3), 2.0),
    )
    B, O = 0.2, 0.25
    F, D = np.linspace(0.1, 0.3, 8), np.linspace(0.4, 0.1, 8)
    expected = _enumerated_fraction(arm, natural, B, O, alpha, F, D)
    assert expected > 0
    from cleverly.inference._hidden import _ratio_inputs

    for level in range(3):
        j, k, f, d, *_ = _ratio_inputs(arm, natural, ((8, B, O, F, D),), level)
        np.testing.assert_array_equal(j, arm.chances[0][:, level])
        np.testing.assert_array_equal(k, a == level)
        np.testing.assert_array_equal(f, F)
        np.testing.assert_array_equal(d, D)
    actual = observed_variance(arm, natural, alpha, (-1 / O, B / O**2), ratio=((8, B, O, F, D),))
    assert actual == pytest.approx(expected, abs=1e-10, rel=1e-9)


def test_fraction_poles():
    from cleverly.inference import _hidden as h

    a = np.ones(1)

    def empty(o):
        cuts = h._qualifying_cuts(a, np.array([np.nan]), 0.05, None)
        return h._ratio_reach(
            cuts,
            np.array([0]),
            a,
            0 * a,
            0.5 * a,
            0.5 * a,
            0.5 * a,
            a,
            a,
            0.0,
            0.05 * a,
            o * a,
            0.05,
        )

    for o in (0.25, np.nextafter(0.25, 0.0), np.nextafter(0.25, 1.0), 0.2):
        assert empty(o) == pytest.approx(0.05 / o - 0.05 / (o + 0.25), abs=1e-10, rel=1e-9)
    assert empty(0.25 + 2**-40) == pytest.approx(0.05 * 2**40 - 0.05 / (0.25 + 2**-40))
    for i in (0, 8, 9):
        b, o, ok = h._moved_means(
            np.array([0.1, 0.8]),
            np.full(2, 0.25),
            np.array([0.4, 0]),
            np.full(2, 0.25),
            np.array([0, 0.5]),
            np.full(2, i * np.spacing(0.25)),
        )
        assert b.tolist() == [0.0, 1.0] and ok.tolist() == [i == 9] * 2
        assert np.all(o == i * np.spacing(0.25))
    assert empty(1e-200) == 0
    for u in (1.0, np.nextafter(1.0, 0.0)):
        cuts = h._qualifying_cuts(a, a, 0.05, None)
        assert h._ratio_reach(
            cuts,
            np.array([0]),
            a,
            0 * a,
            0.25 * a,
            u * a,
            u * a,
            a,
            a,
            0.0,
            0.05 * a,
            0.25 * a,
            0.05,
        ) == pytest.approx(7.8, abs=1e-10, rel=1e-9)


@pytest.mark.parametrize("t", [-2.0, 0.0, 2.0])
def test_fraction_moves(t):
    from cleverly.inference import _hidden as h

    order = np.array([np.inf, 2.0, 2.0 - 1e-10, 1.0])
    cuts = h._qualifying_cuts(order, np.array([np.nan, 0.0, 0.0, 1.0]), 0.1, None)
    w = np.array([0.2, 0.8, 0.25, 0.75])
    g = np.array([0.8, 0.1, 0.3, 0.4])
    u = np.array([0.0, 1.0, 0.3, 0.8])
    p = np.array([0.2, 0.3, 0.4, 0.5])
    group = np.array([0, 0, 1, 1])
    moves = list(zip(*h._risk_moves(cuts, group, w, 1 - g, g, u, 1 - u, p, 1 - p, t), strict=True))
    assert [m[:2] for m in moves] == [(0, 0), (0, 1), (2, pytest.approx(1 - np.sqrt(0.05)))]
    for end, direction, *values in moves:
        target = direction
        for actual, j, x in zip(
            values, [1 - g, g, 1 - g, g], [u, 1 - u, target, target], strict=True
        ):
            pi = p if j is not g else 1 - p
            m = (
                x
                if isinstance(x, np.ndarray)
                else pi * x + (1 - pi) * x * np.exp(t) / (1 - x + x * np.exp(t))
            )
            expected = [sum((w * j * m)[(group == f) & (np.arange(4) <= end)]) for f in range(2)]
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)


def test_fraction_running_totals():
    """Long prefixes are correctly rounded, so the eight-step guard sees a true zero."""
    from math import fsum

    from cleverly.inference import _hidden as h

    x = np.random.default_rng([424, 11]).random((20000, 2)) * [1.0, 1e-9]
    run = h._running_totals(x)
    for i in (0, 1, 777, 19999):
        for k in range(2):
            assert abs(run[i, k] - fsum(x[: i + 1, k])) <= np.spacing(run[i, k])
    assert abs(np.cumsum(x[:, 0])[-1] - fsum(x[:, 0])) > 8 * np.spacing(run[-1, 0])


def test_fraction_rounding():
    from cleverly.inference import _hidden as h

    x = np.nextafter(np.array([0.5]), 1.0)
    removed, added = np.array([2.0**-110]), np.array([2.0**-54])
    b, o, _ = h._moved_means(x, x, removed, removed, added, added)
    np.testing.assert_array_equal([b, o], [x, x])


def test_fraction_signed_sum():
    from cleverly.inference import _hidden as h

    one = np.ones(4)
    cuts = h._qualifying_cuts(one, np.array([np.nan, np.nan, np.nan, 1.0]), 0.05, None)
    q = 1 - cuts[3][0]
    b = q + np.array([1 / 64, 0.375, -1 / 64, 0.0])
    o = np.array([2.0**-60, 0.5, 2.0**-60, q])
    k = np.array([0.0, 0.0, 0.0, 1.0])
    # The signed changes are 2**54, 0.75, -2**54 and zero.
    assert (
        h._ratio_reach(cuts, np.arange(4), one, one, k, b, o, one, one, 0.0, b, o, 0.05) == 0.1875
    )


def test_fraction_nonfinite_change(monkeypatch):
    from cleverly.inference import _hidden as h

    original = h._running_totals

    def checked(x, carry=None):
        assert np.isfinite(x).all()
        return original(x, carry)

    monkeypatch.setattr(h, "_running_totals", checked)
    one = np.ones(2)
    cuts = h._qualifying_cuts(one, np.zeros(2), 0.05, None)
    o = np.array([0.0, 0.5])
    # A finite contribution in the other fold must not rescue this candidate.
    assert (
        h._ratio_reach(cuts, np.arange(2), one, 0 * one, one, o, o, one, one, 0.0, one, o, 0.05)
        == 0
    )


def test_fraction_blocks(monkeypatch):
    from cleverly.inference import _hidden as h

    one = np.ones(3)
    cuts = h._qualifying_cuts(np.arange(3.0, 0, -1), np.array([np.nan, 0, 0]), 0.05, None)
    w = np.array([0.5, 0.25, 0.25])
    f = np.array([0.5, 0.5, 1.0])
    args = (
        cuts,
        np.array([0, 1, 0]),
        w,
        one,
        0 * one,
        f,
        f,
        one,
        one,
        0.0,
        one[:2] / 2,
        one[:2],
        0.05,
    )
    # The middle cut wins and needs the first cut's contribution from the other fold.
    expected = h._ratio_reach(*args)
    monkeypatch.setattr(h, "_CUT_BLOCK", 1)
    assert h._ratio_reach(*args) == expected


def test_fraction_cancellation():
    from cleverly.inference._hidden import observed_variance

    # The first arm has no net gradient. Its empty followers cannot move the bound.
    arm = _record(np.ones(2, int), np.array([1.0, 0.0]), 0.0, q=np.ones(2))
    natural = replace(arm, chances=(np.full((2, 2), 0.5),), response=np.ones((2, 2)))
    assert (
        observed_variance(
            arm, natural, 0.05, (-4.0, 8.0), ratio=((2, 0.5, 0.25, np.ones(2), np.zeros(2)),)
        )
        == 0.0
    )


def test_fraction_unequal_folds():
    from cleverly.inference import _hidden as h

    g = np.array([0.25, 0.4, 0.4])
    u = np.array([0.95, 0.2, 0.2])
    w = np.array([1.0, 0.3, 0.7])
    cuts = h._qualifying_cuts(np.ones(3), np.array([0.0, 0.0, np.nan]), 0.05, None)
    b = np.array([0.05, 0.12, 0.3])
    o = np.array([0.15, 0.2, 0.2])
    d = b[:2] / o[:2] - b[:2] / (o[:2] + g[:2] * (1 - np.sqrt(0.025) - u[:2]))
    r = h._ratio_reach(cuts, np.array([0, 1, 1]), w, 0 * w, g, 1 - u, u, w, w, 0.0, b, o, 0.05)
    assert r == pytest.approx(abs(sum(d)) / 3, abs=1e-10, rel=1e-9)


def test_fraction_invalid_fold():
    from cleverly.inference import _hidden as h

    # Risk 0 leaves four rounding steps in the second fold, so only risk 1 counts.
    one = np.ones(2)
    cuts = h._qualifying_cuts(one, np.full(2, np.nan), 0.05, None)
    b, o, share = np.array([0.2, 0.1]), np.array([0.25, 0.5]), np.array([0.1, 1.0])
    d = o - [0.0, 4 * np.spacing(0.5)]
    kept = b / o - b / (o + share * (1 - d))
    reach = h._ratio_reach(cuts, np.arange(2), one, 0 * one, share, o, d, one, one, 0.0, b, o, 0.05)
    assert reach == pytest.approx(kept.mean(), abs=1e-10, rel=1e-9)


def test_fraction_exits():
    from types import SimpleNamespace

    from cleverly.inference.results import attributable

    attrs = {
        "n": 8,
        "n_clusters": 8,
        "replicate": None,
        "curve_t_reference": False,
        "stamped_df": None,
    }
    for kw in [
        {"n_clusters": 2},
        {"replicate": object()},
        {"stamped_df": 7.0},
        {"curve_t_reference": True},
    ]:
        estimate = SimpleNamespace(**(attrs | kw))
        assert attributable(estimate, None, None, 0.2, 0.25) is estimate


def test_fraction_complete_surface():
    from unittest.mock import patch

    from cleverly.inference import results

    with patch.object(results, "attributable", wraps=results.attributable) as calls:
        fit = _paf()
    _check_fraction(calls, fit["paf"])
    call = next(c for c in calls.call_args_list if c.args[0].scale == "fraction")
    np.testing.assert_array_equal(call.kwargs["surfaces"][1], call.args[1].population.outcome)


def test_fraction_continuous_covariates():
    from unittest.mock import patch

    from scipy.special import expit

    from cleverly.inference import _hidden

    ratios = []
    for i in range(7):
        rng = np.random.default_rng([424, 87065, i])
        x, z, v = rng.normal(size=(3, 500))
        a = rng.binomial(1, expit(0.3 * x - 0.2 * z))
        r = rng.binomial(1, expit(2 - 0.4 * v + 0.1 * a))
        y = rng.binomial(1, expit(-2.3 + 0.3 * x + 0.2 * v + 0.2 * a))
        data = pd.DataFrame({"x": x, "z": z, "v": v, "A": a, "R": r, "Y": np.where(r, y, np.nan)})

        def width(i=i, data=data):
            e = (
                TMLE(
                    outcome_learner=_lr(),
                    treatment_learner=_lr(),
                    missingness_learner=_lr(),
                    cross_fit=False,
                    random_state=i,
                    simultaneous=False,
                    estimands=("par", "paf"),
                )
                .fit(data, outcome="Y", treatment="A", delta="R", covariates=["x", "z", "v"])
                .single()["paf"]
            )
            return e.ci[1] - e.ci[0]

        now = width()
        with patch.object(_hidden, "_ratio_reach", return_value=0.0) as disabled:
            before = width()
            assert disabled.called
        ratios.append(now / before)
    assert np.median(ratios) == pytest.approx(1.0, abs=1e-10, rel=1e-9)


@pytest.mark.parametrize("form", ["one_step", "targeted"])
def test_fraction_ht(form):
    from unittest.mock import patch

    from cleverly.estimators import AdaptiveIPTW
    from cleverly.inference import results
    from tests.unit.test_attributable_mar_stack import _frame

    model = AdaptiveIPTW(
        form=form,
        outcome_learner=_ix(),
        treatment_learner=_lr(),
        missingness_learner=_ix(),
        cross_fit=False,
        random_state=9,
        simultaneous=False,
        estimands=("par", "paf"),
    )
    with (
        patch.object(
            AdaptiveIPTW, "_assemble", autospec=True, side_effect=AdaptiveIPTW._assemble
        ) as builds,
        patch.object(results, "attributable", wraps=results.attributable) as calls,
    ):
        model.fit(_frame(n=800), outcome="Y", treatment="A", delta="Delta", covariates=["W1", "W2"])
    solved = builds.call_args.args[3]
    call = next(c for c in calls.call_args_list if c.args[0].scale == "fraction")
    for owner, mean, surface in zip((0, None), call.args[3:], call.kwargs["surfaces"], strict=True):
        key = next(k for k in solved if k.spec.owner == owner)
        one = form == "one_step"
        g = key.mechanism_initial if one else key.mechanism
        q = key.regression_initial if one else key.regression
        np.testing.assert_array_equal(surface, q)
        x = key.spec.indicator * key.spec.target / g
        d = q * (key.spec.indicator - g) / g
        np.testing.assert_allclose(
            x - d, q + key.spec.indicator * (key.spec.target - q) / g, atol=1e-10, rtol=1e-9
        )
        assert mean == pytest.approx(np.mean(x - d if one else x), abs=1e-10, rel=1e-9)


def test_fraction_count_override():
    from cleverly.inference import _hidden as h

    _, end, v, q = h._qualifying_cuts(
        np.ones(3), np.zeros(3), 0.05, None, count_at_end=np.array([2])
    )
    assert end.tolist() == [2] and v.tolist() == [0]
    assert q[0] == pytest.approx(1 - np.sqrt(0.025))


def test_fraction_fold_units():
    from unittest.mock import patch

    from cleverly.inference import _hidden as h

    w = np.array([0.0, 1.0, 3.0, 37.0, 37.0])
    arm = _record(np.zeros(5, int), np.zeros(5), 0.0, w=w)
    natural = replace(arm, chances=(np.full((5, 2), 0.5),), response=np.ones((5, 2)))
    ratio = tuple((n, 0.2, 0.4, np.full(n, 0.2), np.full(n, 0.4)) for n in (3, 2))
    with patch.object(h, "_ratio_reach", wraps=h._ratio_reach) as calls:
        h.observed_variance(arm, natural, 0.05, (-2.5, 1.25), ratio=ratio)
    assert calls.called
    for call in calls.call_args_list:
        group, u = call.args[1:3]
        np.testing.assert_allclose(np.bincount(group, weights=u), [1.0, 1.0], atol=1e-10, rtol=1e-9)
        assert sorted(u) == [0.25, 0.5, 0.5, 0.75]


@pytest.mark.parametrize("route", ["strata", "fold", "stack", "repeat", "ctmle", "drtmle", "oat"])
def test_fraction_solve_totals(route):
    from unittest.mock import patch

    from cleverly.estimators import CTMLE, DRTMLE
    from cleverly.inference import results
    from tests.unit.test_attributable_mar_stack import _frame

    d = _frame(n=800)
    missing = route not in ("ctmle", "drtmle", "fold")
    if not missing:
        d = d.dropna().reset_index(drop=True)
    if route == "strata":
        d = d[(d.W2 == 0) | d.Y.notna()].reset_index(drop=True)
    opts = {}
    if route == "drtmle":
        opts = {
            "reduced_outcome_learner": LinearRegression(),
            "reduced_mechanism_residual_learner": LinearRegression(),
        }
    if route == "oat":
        opts = {"strategy": "oat", "oat_design": "per_arm"}
    cls = {"ctmle": CTMLE, "drtmle": DRTMLE, "oat": CTMLE}.get(route, TMLE)
    model = cls(
        outcome_learner=_lr(),
        treatment_learner=_lr(),
        missingness_learner=_lr(),
        simultaneous=False,
        cross_fit=route in ("stack", "repeat", "fold"),
        n_folds=3,
        cv_evaluation=route == "fold",
        repeats=3 if route == "repeat" else 1,
        random_state=9,
        estimands=("ate", "par", "paf"),
        **opts,
    )
    with patch.object(results, "attributable", wraps=results.attributable) as calls:
        model.fit(
            d,
            outcome="Y",
            treatment="A",
            delta="Delta" if missing else None,
            covariates=["W1", "W2"],
            strata="W2" if route == "strata" else None,
        )
    parts = [c for c in calls.call_args_list if c.args[0].scale == "fraction"]
    assert len(parts) >= (3 if route in ("fold", "repeat", "strata") else 1)
    for call in parts:
        _, arm, _, B, O = call.args
        F, D = call.kwargs["surfaces"]
        np.testing.assert_allclose(
            np.average([F, D], axis=1, weights=arm.population.weights),
            [B, O],
            rtol=1e-9,
            atol=1e-10,
        )
        if np.isfinite(arm.population.outcome).all():
            np.testing.assert_array_equal(D, arm.population.outcome)


@pytest.mark.parametrize(
    "law,size,truth,limit",
    [("few", 523, 1 - 0.05 / 0.067, 0.140592), ("reference", 532, 1 - 0.0925 / 0.0955, 0.157487)],
)
def test_fraction_oracle(law, size, truth, limit):
    from unittest.mock import patch

    from cleverly.inference import _hidden as h

    original = h._ratio_reach
    seen = []

    def oracle(cuts, *args):
        idx, end, v, q = cuts
        seen.extend(end[v == 1] + 1)
        return original((idx, end, v, np.where(v == 1, 0.78, q)), *args)

    with patch.object(h, "_ratio_reach", oracle):
        e = _sparse_fraction(law)["paf"]
    assert set(seen) == {size}
    assert e.ci[0] <= truth <= e.ci[1]
    assert e.ci[int(law == "reference")] == pytest.approx(limit, abs=5e-7)


def _mar_data(i=4):
    rng = np.random.default_rng([426870119, 71, 3, i, 81])
    w = rng.choice(2, 2000, p=[0.5, 0.5])
    a = rng.binomial(1, np.full(2000, 0.5))
    r = rng.binomial(1, np.where((a == 1) & (w == 1), 0.002, 0.9))
    y = rng.binomial(1, np.array([[0.01, 0.30], [0.05, 0.01]])[a, w])
    return pd.DataFrame({"A": a, "R": r, "Y": np.where(r, y, np.nan), "W": w})


def _mar_fit(d, names=("ey0", "ey1", "ey_obs", "ate", "rr", "or"), *, repeats=1, **kw):
    return (
        TMLE(
            outcome_learner=_ix(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=repeats > 1,
            n_folds=5,
            repeats=repeats,
            simultaneous=False,
            random_state=1,
            estimands=names,
        )
        .fit(d, delta="R", outcome="Y", treatment="A", covariates=["W"], **kw)
        .single()
    )


def _chi_radius(d, noise):
    return noise * np.sqrt(ncx2.ppf(0.95, 1, (d / noise) ** 2)) if noise else d


def test_empty_radius():
    from cleverly.inference._hidden import _empty_radius

    d = np.array([0.0, 0.1, 1.0, 10.0, 1000.0, 100000.0])
    z = norm.isf(0.025)
    np.testing.assert_allclose(
        _empty_radius(d, np.ones_like(d), z, 0.05), _chi_radius(d, 1.0), rtol=1e-11, atol=1e-11
    )
    for shift, noise, q, alpha, target in [
        (1e8, 1.0, z, 0.05, 1e8 + norm.isf(0.05)),
        (0.3, 0.2, 2.0, 2 * norm.sf(2), 0.6380315302368),
        (0.3, 0.0, z, 0.05, 0.3),
        (0.3, 0.2, norm.isf(0.4), 0.8, 0.2 * np.sqrt(ncx2.ppf(0.2, 1, 2.25))),
    ]:
        actual = _empty_radius(np.array([shift]), np.array([noise]), q, alpha)
        assert actual[0] == pytest.approx(target, rel=1e-11, abs=1e-11)


def _small_empty():
    # Fixed exploratory witness, independent of the confirmation streams.
    rng = np.random.default_rng([1741938627, 15, 0, 38, 17])
    w = rng.binomial(1, 0.012, 2000)
    a = rng.binomial(1, 0.5, 2000)
    r = rng.binomial(1, np.where(a * w, 0.02, 0.9))
    y = rng.binomial(1, np.where(a * w, 0.9, 0.05))
    assert not (a * w * r).any()
    return pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan)})


def test_empty_risk_mirror():
    d = _small_empty()
    f = _mar_fit(d)
    rev = _mar_fit(d.assign(Y=1 - d.Y))
    e = f["ey1"]
    expected = _direct_mar(f, "ey1", np.arange(len(d)))
    assert expected > 0
    assert e._mar.gross == pytest.approx(expected, abs=1e-11, rel=1e-11)
    assert e.ci[1] > 0.0602
    for arm in ("ey0", "ey1"):
        x, y = f[arm], rev[arm]
        np.testing.assert_allclose(
            [y.psi, *y.ci], 1 - np.array([x.psi, *x.ci[::-1]]), rtol=0, atol=1e-11
        )


def _direct_mar(f, kind, ids):
    """Enumerate whole prefixes and rebuild the changed link and unit sums directly."""
    from scipy.special import logit

    x, y = (f["ey0"], f["ey_obs"]) if kind == "nat" else (f["ey1"], f["ey0"])
    a, b = x._record, y._record
    p = a.population
    node = p.nodes[0]
    w = p.weights / p.weights.sum()
    z = norm.isf(0.025)

    def evaluate(u, v):
        if kind == "ate":
            return u - v, 1.0, -1.0
        if kind == "ey1":
            return u, 1.0, 0.0
        if kind == "or":
            return logit(u) - logit(v), 1 / (u * (1 - u)), -1 / (v * (1 - v))
        return np.log(u / v), 1 / u, -1 / v

    def noise(s, t):
        amounts = (s * x.influence_curve + t * y.influence_curve) / len(w)
        return np.linalg.norm(np.bincount(ids, amounts))

    base, s, t = evaluate(x.psi, y.psi)
    total = 0.0
    for j, h in enumerate(a.chances[0].T):
        g = b.chances[0][:, j]
        mass = w * abs(s * h + t * g)
        own = node.taken == j
        seen = own & np.isfinite(p.outcome) & (w > 0)
        l = w * s * h / node.bounded[:, j]
        r = w * t * (g / node.bounded[:, j] if kind != "nat" else 1 / b.response[:, j])
        credit = np.bincount(ids, np.where(seen, l * a.residuals[0] + r * b.residuals[0], 0.0))
        pred = a.predictions[0][:, j]
        best = free = 0.0
        for order, value in [
            (abs(l + r), None),
            (mass / node.raw[:, j], None),
            (-pred, 0),
            (pred, 1),
        ]:
            idx = np.flatnonzero(mass > 0)
            idx = idx[np.argsort(-order[idx])]
            for end in range(1, len(idx) + 1):
                if end < len(idx) and np.isclose(
                    order[idx[end]], order[idx[end - 1]], rtol=1e-9, atol=0
                ):
                    continue
                cut = idx[:end]
                followers = cut[seen[cut]]
                responses = np.unique(p.outcome[followers])
                if len(responses) > 1 or (
                    len(responses) and value is not None and responses[0] != value
                ):
                    break
                m = len(np.unique(ids[followers]))
                q = 1 - 0.025 ** (1 / m) if m else 1.0
                for target in [q if responses[0] == 0 else 1 - q] if m else [0.0, 1.0]:
                    arms = f.fluctuations["mean"].targeted.arms
                    sx = arms[int(kind != "nat")]
                    sy = (
                        f.fluctuations["natural_course"].targeted.observed
                        if kind == "nat"
                        else arms[0]
                    )
                    u = x.psi + sum((w * h * (target - sx))[cut])
                    v = y.psi + sum((w * (own if kind == "nat" else g) * (target - sy))[cut])
                    if kind not in ("ate", "ey1") and (
                        min(u, v) <= 8 * np.spacing(max(x.psi, y.psi))
                        or (kind == "or" and max(u, v) >= 1 - 8 * np.spacing(1.0))
                    ):
                        continue
                    moved, i, k = evaluate(u, v)
                    d = abs(moved - base)
                    if kind in ("ate", "ey1"):
                        original = moved_noise = noise(s, t)
                        removed = sum((w * h * sx)[cut])
                        added = target * sum((w * h)[cut])
                        if (
                            kind == "ey1"
                            and x._range_scale() is not None
                            and 0 < x.psi < 1
                            and u > 8 * np.spacing(max(x.psi, removed, added))
                            and 1 - u > 8 * np.spacing(1.0)
                        ):
                            scale = x.psi * (1 - x.psi)
                            delta = abs(logit(u) - logit(x.psi)) * scale
                            d = max(d, delta) if m else delta
                            moved_noise *= scale / (u * (1 - u))
                        reach = d**2 if m else (d + z * moved_noise) ** 2 - (z * original) ** 2
                        if kind == "ey1" and not m:
                            radius = _chi_radius(d, moved_noise)
                            free = max(free, (radius / z) ** 2 - original**2)
                        reach = max(reach, (q * sum(mass[cut])) ** 2)
                    elif m:
                        reach = d * d + z * z * max(0, noise(i, k) ** 2 - noise(s, t) ** 2)
                    else:
                        reach = (d + z * noise(i, k)) ** 2 - (z * noise(s, t)) ** 2
                    best = max(best, reach)
        total += max(free, best / z**2 - credit @ credit)
    return total


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("kind", ["rr", "or", "nat", "ey1", "ate"])
def test_mar_direct(kind, grouped):
    d = _mar_data()
    ids = np.arange(len(d)) // (4 if grouped else 1)
    f = _mar_fit(d.assign(Z=ids), **({"id": "Z"} if grouped else {}))
    e = f.ratio("ey0", "ey_obs", kind="rr") if kind == "nat" else f[kind]
    gross = _direct_mar(f, kind, ids)
    node = 0 if e.node is None else e.node.node_variance
    assert gross > node
    assert e._added == pytest.approx(gross - node, abs=1e-11, rel=1e-11)
    if kind in ("rr", "or"):
        for other in (
            _mar_fit(d.assign(Z=ids), (kind,), **({"id": "Z"} if grouped else {}))[kind],
            f.ratio("ey1", "ey0", kind=kind),
            f.ratio("ey0", "ey1", kind=kind),
        ):
            assert other._added == pytest.approx(e._added, abs=1e-11, rel=1e-11)


@pytest.fixture(scope="module", params=[(1, False), (1, True), (3, False), (3, True)])
def missing_fit(request):
    repeats, grouped = request.param
    d = _mar_data()
    return _mar_fit(
        d.assign(Z=np.arange(len(d)) // 4),
        ("ey0", "ey1", "ey_obs", "ate", "par", "rr"),
        repeats=repeats,
        id="Z" if grouped else None,
    )


@pytest.mark.parametrize("c", [2, -1, -3, 0.01])
@pytest.mark.parametrize("key,top", [("ate", "ey1"), ("par", "ey_obs")])
def test_missing_scaled_difference(missing_fit, c, key, top):
    shift = 0.25 if c == -1 else 0.0
    e = missing_fit.contrast(lambda p: shift + c * (p[0] - p[1]), [top, "ey0"])
    fitted = missing_fit[key]
    assert e.std_error == pytest.approx(abs(c) * fitted.std_error, rel=1e-9)
    assert e.ci == pytest.approx(sorted(shift + c * x for x in fitted.ci), rel=1e-9)
    assert not e._inherited_flag


@pytest.mark.parametrize("c,names", [(1, ["ey1"]), (-3, ["ey1", "ey0"])])
def test_missing_scaled_level(missing_fit, c, names):
    e = missing_fit.contrast(lambda p: c * p[0], names)
    fitted = missing_fit["ey1"]
    assert e.std_error == pytest.approx(abs(c) * fitted.std_error, rel=1e-9)
    assert e.ci == pytest.approx(sorted(c * x for x in fitted.ci), rel=1e-9)
    assert not e._inherited_flag


@pytest.mark.parametrize("weights", [(1, -0.99), (1, -1, 0.01), (0.5, 0.5)])
def test_missing_combined_contrast(missing_fit, weights):
    names = ["ey1", "ey0", "ey_obs"][: len(weights)]
    e = missing_fit.contrast(lambda p: p @ weights, names)
    assert e._added or e._split_added
    assert not e._inherited_flag and e.bounds is None


@pytest.mark.parametrize(
    "function,names,key,slope",
    [
        (lambda p: p[0] ** 2, ["ey1"], "ey1", lambda x: 2 * x),
        (lambda p: (p[0] - p[1]) ** 2, ["ey1", "ey0"], "ate", lambda x: 2 * x),
    ],
)
def test_missing_nonlinear_function_has_no_range(missing_fit, function, names, key, slope):
    e = missing_fit.contrast(function, names)
    assert not e.range_interval and e.components is None and e.bounds is None
    if missing_fit._median_draws > 1:
        return
    assert e.std_error == pytest.approx(
        abs(slope(missing_fit[key].psi)) * missing_fit[key].std_error, rel=1e-6
    )
    low, high = e.ci
    assert e.psi - low == pytest.approx(high - e.psi)


def test_missing_probe_domain_and_clipping():
    import warnings

    from cleverly.inference.results import _is_linear

    def limited(p):
        if p[0] < 0.3:
            raise RuntimeError
        return p[0]

    with warnings.catch_warnings(action="error"):
        for fn in (limited, lambda p: np.log(p[0] - 0.3), lambda p: min(p[0], 0.8)):
            assert not _is_linear(fn, [0.4], [1.0])
    assert not _is_linear(lambda p: p[0] + max(0, p[0] - 0.5) * (1 - p[0]), [0.4], [1.0])
    assert not _is_linear(lambda p: p[0] + (p[1] - 0.4) ** 2, [0.3, 0.4], [1.0, 0.0])


def test_missing_local_difference():
    f = _mar_fit(_mar_data(), ("ey1", "ey0", "ey_obs", "par"))
    a, b = f["ey1"].psi, f["ey0"].psi
    e = f.contrast(lambda p: p[0] - p[1] + (p[0] - a) * (p[1] - b), ["ey1", "ey0"])
    assert e.components is None and e.bounds is None and e._added > 0
    shifted = f.contrast(lambda p: 1 + 0.01 * p[0] - 0.01 * p[1], ["ey1", "ey0"])
    assert shifted.std_error == pytest.approx(0.01 * e.std_error, rel=1e-9)
    e = f.contrast(lambda p: (p[0] - p[1]) ** 2, ["ey_obs", "ey0"])
    assert e.std_error == pytest.approx(2 * f["par"].psi * f["par"].std_error)
    assert e.ci[0] + e.ci[1] == pytest.approx(2 * e.psi)


@pytest.mark.parametrize("key,top", [("ate", "ey1"), ("par", "ey_obs"), ("ey1", "ey1")])
@pytest.mark.parametrize("shift,c", [(0.0, 1.0), (1.0, 0.01)])
def test_missing_failed_probe_keeps_the_allowance(missing_fit, key, top, shift, c):
    """A line that the check cannot follow loses the fitted range, never the variance."""
    names = [top] if key == "ey1" else [top, "ey0"]

    def line(p):
        # Every draw's estimate lies inside this window, and every point of the check outside.
        if any(abs(x - y) > 1e-3 for x, y in zip(p, here[0], strict=True)):
            raise RuntimeError("no value here")
        # Written term by term, the two slopes round apart.
        return shift + c * p[0] - (c * p[1] if len(p) > 1 else 0.0)

    draws = [r.estimates for r in missing_fit._repeats] or [missing_fit.estimates]
    for estimates in draws:
        here = [[estimates[name].psi for name in names]]
        e = smooth_contrast(
            estimates, line, names, n=missing_fit.n, cluster=missing_fit.data.cluster
        )
        full = smooth_contrast(
            estimates,
            lambda p: p[0] - p[1] if len(p) > 1 else p[0],
            names,
            n=missing_fit.n,
            cluster=missing_fit.data.cluster,
        )
        assert full._added > 0
        assert e.std_error == pytest.approx(c * full.std_error, rel=1e-6)
        assert sum(e.ci) == pytest.approx(2 * e.psi)
        assert not e._inherited_flag


def test_missing_mixed_range():
    f = _mar_fit(_mar_data(), ("ey1",), repeats=3)
    e = f.contrast(
        lambda p: p[0] + max(0, p[0] - 0.68) * (1 - p[0]),
        ["ey1"],
        gradient=lambda p: np.ones(1),
        scale="level",
    )
    assert e._split_added and e.bounds is None
    assert sum(e.ci) == pytest.approx(2 * e.psi)


def test_missing_weighted_par():
    d = _mar_data()
    f = _mar_fit(d.assign(w=1 + 0.3 * d.W), ("ey_obs", "ey0", "par"), weights="w")
    e = f.contrast(lambda p: p[0] - p[1], ["ey_obs", "ey0"])
    assert e.ci == pytest.approx(f["par"].ci, rel=1e-9)


def test_linear_probe():
    from cleverly.inference.results import _is_linear

    psi = [0.0512, 0.0512]
    assert _is_linear(lambda p: 3 - 2 * (p[0] - p[1]), psi, [-2.0, 2.0])
    # The same value and slopes as the difference at these estimates.
    assert not _is_linear(lambda p: p[0] - p[1] + (p[0] - p[1]) ** 2, psi, [1.0, -1.0])
    assert not _is_linear(
        lambda p: p[0] - p[1] + (p[0] - psi[0]) * (p[1] - psi[1]), psi, [1.0, -1.0]
    )
    assert not _is_linear(lambda p: np.log(p[0]), psi, [1 / psi[0], 0.0])


def test_missing_supplied_gradient_is_exact(missing_fit):
    def doubled(gap):
        return missing_fit.contrast(
            lambda p: 2 * (p[0] - p[1]),
            ["ey1", "ey0"],
            gradient=lambda p: np.array([2.0, -2.0 * (1 - gap)]),
        )

    same, near = doubled(0.0), doubled(1e-10)
    assert same.std_error == pytest.approx(2 * missing_fit["ate"].std_error, rel=1e-12)
    assert near._added or near._split_added
    assert not near._inherited_flag and near.components is None and near.bounds is None


def test_missing_unused_level(missing_fit):
    e = missing_fit.contrast(lambda p: p[1], ["ey1", "ey0"])
    assert not e._added and not e._split_added and not e._inherited_flag


def test_missing_differences_keep_their_own_allowance(missing_fit):
    f = missing_fit
    for name, top in (("ate", "ey1"), ("par", "ey_obs")):
        fitted = f[name]
        derived = f.contrast(lambda p: p[0] - p[1], [top, "ey0"])
        assert fitted.std_error > 0.1
        assert derived.std_error == pytest.approx(fitted.std_error, rel=1e-9)


def test_mar_arithmetic():
    from cleverly.inference import _hidden as h

    assert h._mar_reach(0.3, 2, 0.1, 0.2, True) == pytest.approx(0.45)
    assert h._mar_reach(0.3, 2, 0.1, 0.2, False) == pytest.approx(0.21)
    assert h._mar_reach(0.3, 2, 0.1, 0.05, False) == pytest.approx(0.09)
    assert h._mar_reach(1e180, 2, 0.1, 0.2, True) == 0
    amount = np.array([0.03, -0.02])
    assert h._cluster_credit(amount, np.zeros(2, int)) == pytest.approx(0.0001)
    assert h._cluster_credit(amount, np.arange(2)) == pytest.approx(0.0013)
    assert h._cluster_credit(np.array([0.03, -0.03]), np.zeros(2, int)) == 0
    x = np.array([0.25])
    for n in (0, 4, 8, 16):
        a = np.array([n * np.spacing(0.25)])
        moved, _, _ = h._moved_means(x, x, x, x, a, a)
        assert h._mar_guard(x, x, a, moved, "rr") == (n > 8)
    assert not h._mar_guard(x, x, x, np.array([1 - 8 * np.spacing(1.0)]), "or")
    tiny = np.array([1e-150])
    assert h._mar_guard(tiny, tiny, tiny, tiny, "rr")
    assert not h._mar_guard(
        np.repeat(x, 2), np.repeat(x, 2), np.repeat(x, 2), np.array([0.2, 0.0]), "rr"
    )


def test_mar_prefixes():
    from cleverly.inference import _hidden as h

    order = np.array([np.inf, 1.0, 1.0 - 5e-10, 0.5, 0.25])
    for v in (0.0, 1.0):
        y = np.array([np.nan, v, v, v, 1 - v])
        idx, end, values, q = h._qualifying_cuts(
            order, y, 0.05, None, units=np.array([0, 1, 1, 2, 2])
        )
        assert end.tolist() == [0, 2, 3]
        assert np.isnan(values[0]) and list(values[1:]) == [v, v]
        np.testing.assert_allclose(q, [1, 0.975, 1 - np.sqrt(0.025)])
        a = np.ones(5)
        moves = list(
            zip(
                *h._risk_moves((idx, end, values, q), np.zeros(5, int), a, a, a, a, a, a, a, 0),
                strict=True,
            )
        )
        assert [r[1] for r in moves[:2]] == [0.0, 1.0]
        assert moves[2][1] == pytest.approx(0.025 if v else 0.975)
        assert h._qualifying_cuts(order, y, 0.05, int(1 - v))[1].tolist() == [0]
    assert not h._qualifying_cuts(
        np.ones(2), np.array([0.0, 1.0]), 0.05, None, units=np.zeros(2, int)
    )[1].size


def test_mar_signed_folds():
    from cleverly.inference import _hidden as h

    first = []
    second = []
    for block, (p, q) in enumerate(((0.2, 0.5), (0.6, 0.5))):
        # A common policy mass in the first two rows. Both outcomes occur
        # among the remaining followers at once, ending every scan.
        a = np.array([1, 1, 1, 1, 0, 0])
        y = np.array([np.nan, np.nan, 0.0, 1.0, 0.0, 1.0])
        ids = np.arange(6) + 6 * block
        raw = np.full((6, 2), 0.5)
        raw[:2, 1] = 0.0
        for target, arm, risk in ((first, 1, p), (second, 0, q)):
            rec = _record(a, y, float(arm), raw=raw, rows=ids)
            surface = h._Surface(np.full((6, 2), risk), np.zeros(6), ids, (6,), (risk,))
            target.append(replace(rec, surface=surface, orders=((raw, raw, False),)))
    one, zero = h.fold_record(first), h.fold_record(second)
    z = norm.isf(0.025)
    for pooled in (False, True):
        expected = []
        for t in (0.0, 1.0):
            risks = np.array([0.2, 0.6])
            new = (2 * risks + t) / 3
            if pooled:
                expected.append(abs(np.log(new.mean() / risks.mean())))
            else:
                expected.append(abs(np.log(new / risks).mean()))
        bound = h._mar_bound(one, zero, "rr", 0.05, pooled, False)
        assert z * np.sqrt(bound) == pytest.approx(max(expected), abs=1e-11)
    np.testing.assert_allclose(h._mar_pool(np.array([0.3, -0.1]), True), [0.1])
    np.testing.assert_allclose(h._mar_average(np.array([[0.3, -0.1]])), [0.1])


def test_mar_readers():
    from cleverly.inference import influence

    f = _mar_fit(_mar_data())
    e = f["ate"]
    assert e.interval_scale == "mover"
    original = replace(e, _mar=None)
    assert e._pre_mar_std_error() == original.std_error
    assert e._added > 0
    for alpha in (0.05, 0.2):
        half = norm.isf(alpha / 2) * e._plugin_std_error() + 0.002
        lo, hi = original._interval_limits(alpha, 0.002)
        assert e._interval_limits(alpha, 0.002) == pytest.approx(
            (min(lo, e.psi - half), max(hi, e.psi + half))
        )
    lows, highs = e._grid_limits(0)
    for i in (10, 50, -5):
        assert (lows[i], highs[i]) == pytest.approx(
            e._interval_limits(influence._INVERSION_GRID[i], 0)
        )
    assert e.wald_test(e.ci[0]).pvalue == pytest.approx(0.05, abs=1e-8)
    scale = Transform("times_ten", lambda x: 10 * x, lambda x: x / 10, lambda x: 10.0)
    assert transform_estimate(e, scale)._added == pytest.approx(100 * e._added)
    assert replace(e, inference="separated_score_plugin")._added == 0


def test_mar_node_credit():
    from types import SimpleNamespace

    e = _mar_fit(_mar_data())["rr"]
    contrast = replace(_ratio()._contrast, bound=0.03)
    both = replace(
        e,
        node=SimpleNamespace(
            node_variance=0.01,
            gradient=np.ones(1),
            loadings=SimpleNamespace(bound=lambda gradient: 0.01 * gradient[0] ** 2),
        ),
        _mar=replace(e._mar, gross=0.04),
        _contrast=contrast,
        skew_interval=True,
    )
    assert both._before_mar == pytest.approx(0.02)
    assert both._added == pytest.approx(0.03)


@pytest.mark.parametrize("law", ["few", "ref_p2", "extrap"])
def test_mar_symmetries(law):
    extra = law == "extrap"
    ref = law == "ref_p2"
    rng = np.random.default_rng([426, 9001, sum(map(ord, law)), 0])
    w = rng.choice(2, 2000, p=[0.5, 0.5] if extra else [0.75, 0.25])
    a = rng.binomial(1, np.full(2000, 0.5 if extra else 0.4))
    r = rng.binomial(
        1, np.where((w == 1) & (a != int(ref)), 0.002 if extra else 0.007 if ref else 0.01, 0.9)
    )
    risks = (
        [[0.01, 0.30], [0.05, 0.01]]
        if extra
        else [[0.05, 0.22], [0.1, 0.1]]
        if ref
        else [[0.05, 0.05], [0.05, 0.22]]
    )
    y = rng.binomial(1, np.array(risks)[a, w])
    d = pd.DataFrame({"W": w, "A": a, "R": r, "Y": np.where(r, y, np.nan)})
    f = _mar_fit(d)
    for k in ("rr", "or", "nat", "ate", "ey1"):
        e = f.ratio("ey0", "ey_obs") if k == "nat" else f[k]
        assert e._mar.gross == pytest.approx(
            _direct_mar(f, k, np.arange(len(w))), abs=1e-11, rel=1e-11
        )
    rev = f.ratio("ey_obs", "ey0")
    assert rev._added == pytest.approx(f.ratio("ey0", "ey_obs")._added)
    assert f.ratio("ey0", "ey1", kind="or")._added == pytest.approx(f["or"]._added)
    flipped = ratio_contrast(
        f.estimates, "ey0", "ey1", kind="or", name="reverse", n=len(w), complement=True
    )
    assert flipped._added == pytest.approx(f["or"]._added)


def test_mar_replays():
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_missingness_tilt_targeted import _tilt_targets, targeted_tilt_estimates

    d = _mar_data()
    d["weight"] = np.where(np.arange(len(d)) % 13, 1.0, 0.0)
    f = _mar_fit(d, weights="weight")
    saved = loads(dumps(f))
    other = _mar_fit(
        d.iloc[::-1].assign(weight=d.weight * 37).reset_index(drop=True), weights="weight"
    )
    replay, _ = f.estimator.retarget(f.data, f.nuisance, estimands=f.config.estimands)
    tilted, _ = targeted_tilt_estimates(
        f, f._repeats[0], list(_tilt_targets(f).values()), 0.0, dict.fromkeys(f.data.arm_codes, 1.0)
    )
    for name in ("ey1", "ate", "rr", "or"):
        e = f[name]
        for copy in (saved[name], replay[name], tilted[name]):
            assert copy._added == pytest.approx(e._added, abs=1e-11, rel=1e-11)
        assert other[name]._added == pytest.approx(e._added, rel=1e-7)
    assert saved.ratio("ey0", "ey_obs").ci == f.ratio("ey0", "ey_obs").ci


def test_mar_splits():
    f = _mar_fit(_mar_data(), repeats=3)
    for k in ("rr", "or", "ey1", "ate"):
        e = f[k]
        pieces = [part.estimates[k] for part in f._repeats]
        assert any(x._added > 0 for x in pieces)
        assert e._mar is None and e._added == 0
        assert e.variance >= np.median([x.variance + x._added for x in pieces]) - 1e-12
    for k in ("rr", "or"):
        assert f.ratio("ey1", "ey0", kind=k).variance == pytest.approx(f[k].variance)


def test_blocked_mar_links(monkeypatch):
    """Cut blocks keep both empty directions and each earlier fold's totals."""
    from cleverly.inference import _hidden as h

    assert h._mar_average(np.array([[2.0**54, 0.75, -(2.0**54), 0.0]])).item() == 0.1875
    x = np.full(2, 0.25)
    c = np.broadcast_to(x, (3, 2))
    a = np.array([[16, 16], [16, 8], [8, 16]]) * np.spacing(0.25)
    moved, _, _ = h._moved_means(x, x, c, c, a, a)
    np.testing.assert_array_equal(h._mar_guard(x, c, a, moved, "rr"), [True, False, False])
    f = _mar_fit(_mar_data())
    left, right = f["ey1"]._record, f["ey0"]._record
    original = h._risk_moves
    sizes = []

    def checked(*args):
        result = original(*args)
        sizes.append(len(result[0]))
        return result

    monkeypatch.setattr(h, "_CUT_BLOCK", 1)
    monkeypatch.setattr(h, "_risk_moves", checked)
    for kind, key in (("level", "ey1"), ("difference", "ate"), ("rr", "rr"), ("or", "or")):
        other = left if kind == "level" else right
        gross = h._mar_bound(left, other, kind, 0.05, False, kind == "level")
        assert gross == pytest.approx(f[key]._mar.gross, abs=1e-11, rel=1e-11)
    # Split the raw ordering into an empty first block and a responding second.
    pop = left.population
    node = pop.nodes[0]
    raw = node.raw.copy()
    missing = np.flatnonzero(~np.isfinite(pop.outcome))[0]
    seen = np.flatnonzero((node.taken == 1) & np.isfinite(pop.outcome))[0]
    raw[missing, 1], raw[seen, 1] = 0.0, 1e-12
    arm = replace(left, population=replace(pop, nodes=(replace(node, raw=raw),)))
    with monkeypatch.context() as control:
        control.setattr(h, "_CUT_BLOCK", 8192)
        control.setattr(h, "_risk_moves", original)
        expected = h._mar_bound(arm, arm, "level", 0.05, False, True)
    assert h._mar_bound(arm, arm, "level", 0.05, False, True) == expected
    assert set(sizes) == {1, 2}


@pytest.mark.parametrize("kind,logit", [("level", False), ("level", True), ("difference", False)])
def test_empty_linear_reach(kind, logit):
    """Removing all fitted risk hits the pole. The opposite move is zero."""
    from cleverly.inference import _hidden as h

    ids = np.arange(8)
    raw = np.full((8, 2), 0.5)
    raw[:4, 1] = 0.0
    y = np.array([np.nan] * 4 + [0.0, 1.0] * 2)
    rec = _record(np.array([1] * 6 + [0, 0]), y, 1.0, raw=raw)
    fitted = np.repeat([[1.0], [0.0]], 4, axis=0).repeat(2, axis=1)
    curve = np.repeat([0.5, -0.5], 4)
    surface = h._Surface(fitted, curve, ids, (8,), (0.5,))
    first = replace(rec, surface=surface)
    other = replace(first, chances=(1 - first.chances[0],), surface=replace(surface, curve=-curve))
    z = norm.isf(0.025)
    noise = (0.5 if kind == "level" else 1.0) / np.sqrt(8)
    gross = h._mar_bound(first, other, kind, 0.05, False, logit)
    assert gross == pytest.approx((0.25 + z * noise) / z**2, abs=1e-11, rel=1e-11)


def test_empty_interior_logit_reach():
    """Toward the middle both the inverse-scaled move and the noise shrink."""
    from cleverly.inference import _hidden as h

    raw = np.full((10, 2), 0.5)
    raw[0, 1] = 0.0
    y = np.array([np.nan, 1.0, 1.0] + [0.0] * 7)
    rec = _record(np.ones(10, int), y, 1.0, raw=raw)
    fitted = np.column_stack([np.nan_to_num(y)] * 2)
    surface = h._Surface(fitted, fitted[:, 1] - 0.2, np.arange(10), (10,), (0.2,))
    arm = replace(rec, surface=surface)
    z = norm.isf(0.025)
    s = np.sqrt(0.16 / 10)
    delta = 0.16 * np.log(12 / 7)
    expected = (delta + z * s * 0.16 / 0.21) ** 2 - (z * s) ** 2
    assert expected > 0.1**2
    assert h._mar_bound(arm, arm, "level", 0.05, False, True) == pytest.approx(
        expected / z**2, abs=1e-11, rel=1e-11
    )


@pytest.fixture(params=[False, True])
def independent_noise(request, monkeypatch):
    """Retain the original numerical witnesses with row noise omitted."""
    from cleverly.inference import results

    original = results.attributable

    def omit(*args, **kw):
        kw["iid"] = None
        return original(*args, **kw)

    if not request.param:
        monkeypatch.setattr(results, "attributable", omit)
    return request.param


@pytest.mark.parametrize("shared", [True, False])
def test_empty_fold_units(shared):
    """A zero-weight observation ties the missing rows. Only the latter move."""
    from cleverly.inference import _hidden as h

    records = []
    for k, (risk, amount) in enumerate(((0.2, 0.03), (0.4, -0.02))):
        raw = np.full((6, 2), 0.5)
        raw[:3, 1] = 0.0
        rows = np.arange(6) + 6 * k
        ids = rows.copy()
        if shared:
            ids[1] = 1
        curve = np.zeros(6)
        curve[1] = amount * 12
        rec = _record(
            np.ones(6, int),
            np.array([1.0, np.nan, np.nan, 0.0, 1.0, 0.0]),
            1.0,
            raw=raw,
            rows=rows,
            w=np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            residual=np.full(6, 0.9),
        )
        surface = h._Surface(np.full((6, 2), risk), curve, ids, (6,), (risk,))
        records.append(replace(rec, surface=surface))
    arm = h.fold_record(records)
    z = norm.isf(0.025)
    noise = np.sqrt(0.0001 if shared else 0.0013)
    expected = (_chi_radius(0.4 * 0.7, noise) / z) ** 2 - noise**2
    assert expected > 0
    assert h._mar_bound(arm, arm, "level", 0.05, False, False) == pytest.approx(
        expected, abs=1e-12, rel=1e-12
    )


def test_empty_risk_readers():
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_missingness_tilt_targeted import _tilt_targets, targeted_tilt_estimates

    d = _small_empty()
    d["weight"] = (np.arange(len(d)) % 23 != 0).astype(float)
    f = _mar_fit(d, weights="weight")
    e = f["ey1"]
    assert e._added > 0 and e.ci[1] > 0.0602
    assert transform_estimate(e, Transform.log())._added * e.psi**2 == pytest.approx(e._added)
    assert loads(dumps(f))["ey1"].ci == e.ci
    reverse = _mar_fit(
        d.iloc[::-1].assign(weight=d.weight * 37).reset_index(drop=True), weights="weight"
    )
    np.testing.assert_allclose(reverse["ey1"].ci, e.ci, atol=1e-11, rtol=0)
    ret, _ = f.estimator.retarget(f.data, f.nuisance, estimands=f.config.estimands)
    assert ret["ey1"]._added == pytest.approx(e._added)
    assert replace(e, inference="separated_score_plugin")._added == 0
    for gamma in (0.0, 0.4):
        tilted, ok = targeted_tilt_estimates(
            f,
            f._repeats[0],
            list(_tilt_targets(f).values()),
            gamma,
            dict.fromkeys(f.data.arm_codes, 1.0),
        )
        assert ok
        if gamma:
            assert tilted["ey1"]._mar is None
        else:
            assert tilted["ey1"]._added == pytest.approx(e._added)
    ids = np.arange(len(d)) // 4
    clustered = _mar_fit(d.assign(Z=ids), id="Z")
    assert clustered["ey1"]._mar.gross == pytest.approx(_direct_mar(clustered, "ey1", ids))
    repeated = _mar_fit(d, repeats=3)
    assert repeated["ey1"]._added == 0 and repeated["ey1"]._mar is None
    assert any(split.estimates["ey1"]._added > 0 for split in repeated._repeats)


def _thin_frame():
    rng = np.random.default_rng([1844529071, 4, 0, 19])
    w = rng.choice(2, 2000, p=[0.988, 0.012])
    a = rng.binomial(1, 0.5, len(w))
    r = rng.binomial(1, np.where(a * w, 0.02, 0.9))
    y = rng.binomial(1, np.where(a * w, 0.9, 0.05))
    i = np.arange(len(w))
    return pd.DataFrame(
        {
            "A": a,
            "R": r,
            "W": w,
            "Y": np.where(r, y, np.nan),
            "Z": i // 4,
            "wt": (i % 13 != 0).astype(float),
        }
    )


def _linear_risk(f, weights, names=("ey1", "ey0", "ey_obs"), **options):
    return f.contrast(
        lambda p: p @ weights,
        list(names[: len(weights)]),
        gradient=lambda p: np.array(weights, float),
        **options,
    )


def test_missing_combined_failed_probe():
    f = _mar_fit(_thin_frame())
    point = np.array([f[k].psi for k in ("ey1", "ey0")])

    def limited(p):
        if max(abs(p - point)) > 1e-3:
            raise ValueError
        return 3 + p[0] + 0.1 * p[1]

    line = _linear_risk(f, (1, 0.1))
    assert line._added > 0
    for fn in (limited, lambda p: p[0] + 0.1 * p[1] + np.prod(p - point)):
        e = f.contrast(fn, ["ey1", "ey0"])
        assert e.std_error == pytest.approx(line.std_error, rel=1e-8)
        assert e._nonlinear_mar and not line._nonlinear_mar
        assert sum(e.ci) == pytest.approx(2 * e.psi)
        assert e.components is None and not e._inherited_flag
    for options in (
        {"scale": "ratio"},
        {"transform": Transform("log", np.log, np.exp, lambda x: 1 / x)},
    ):
        mapped = _linear_risk(f, (1, 0.1), **options)
        assert mapped._mar.gross == pytest.approx(line._mar.gross / line.psi**2)


def test_missing_combined_cv():
    frame = _mar_data()
    f = (
        TMLE(
            outcome_learner=_ix(),
            treatment_learner=_lr(),
            missingness_learner=_ix(),
            cross_fit=True,
            cv_evaluation=True,
            n_folds=5,
            random_state=1,
            simultaneous=False,
            estimands=("ey1", "ey0", "ate"),
        )
        .fit(frame, delta="R", outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    e = _linear_risk(f, (1, -1))
    assert e.components is None and not e.skew_interval
    assert e.ci == pytest.approx(f["ate"].ci, rel=1e-8)
    assert _linear_risk(f, (0.5, 0.5))._added > 0


def _direct_gradient(records, slopes):
    """Enumerate whole prefixes and replace each fitted row directly."""
    from cleverly.inference.node_variance import BOUNDARY_ALPHA_SPLIT

    p = records[0].population
    node = p.nodes[0]
    x = records[0].surface
    sizes = np.asarray(x.sizes)
    k = len(sizes)
    fold = np.repeat(np.arange(k), sizes)
    w = p.weights / np.bincount(fold, p.weights)[fold] / k
    z = norm.isf(0.025)

    def squared(v):
        return np.sum(np.bincount(x.units, v) ** 2)

    pairs = list(zip(records, slopes, strict=True))
    s = squared(sum(g * r.surface.curve for r, g in pairs) / (k * sizes[fold])) ** 0.5
    total = 0.0
    for a, pred in enumerate(records[0].predictions[0].T):
        seen = (node.taken == a) & node.active & np.isfinite(p.outcome) & (w > 0)
        mass = w * abs(sum(g * r.chances[0][:, a] for r, g in pairs))
        use = np.flatnonzero(node.active & (mass > 0))
        coeff = [
            w
            * g
            * (
                r.chances[0][:, a] / node.bounded[:, a]
                if r.response is None
                else 1 / r.response[:, a]
            )
            for r, g in pairs
        ]
        credit = squared(
            np.where(
                seen, sum(l * r.residuals[0] for l, r in zip(coeff, records, strict=True)), 0.0
            )
        )
        best = free = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = mass / node.raw[:, a]
        for order, required in [(abs(sum(coeff)), None), (raw, None), (-pred, 0), (pred, 1)]:
            rows = sorted(use, key=lambda i: -order[i])
            ties = np.isclose(order[rows[:-1]], order[rows[1:]], atol=0, rtol=1e-9)
            for m in np.flatnonzero(np.r_[~ties, True]) + 1:
                ix = np.array(rows[:m])
                responders = ix[seen[ix]]
                y = set(p.outcome[responders])
                if len(y) > 1 or (y and required is not None and required not in y):
                    break
                count = len(set(x.units[responders]))
                q = 1 - (0.05 * BOUNDARY_ALPHA_SPLIT) ** (1 / count) if count else 1.0
                best = max(best, (q * mass[ix].sum() / z) ** 2)
                for target in [q if 0 in y else 1 - q] if count else [0.0, 1.0]:
                    shift = 0.0
                    for r, g in pairs:
                        h = r.chances[0][:, a] if r.response is None else node.taken == a
                        fitted = r.surface.fitted[:, a if r.response is None else 0]
                        change = np.bincount(
                            fold[ix], k * w[ix] * h[ix] * (target - fitted[ix]), minlength=k
                        )
                        old = np.array(r.surface.means)
                        shift += g * (np.clip(old + change, 0, 1) - old).mean()
                    d = abs(shift)
                    best = max(best, (d / z) ** 2 + (0 if count else 2 * d * s / z))
                    if not count:
                        free = max(free, (_chi_radius(d, s) / z) ** 2 - s * s)
        total += max(free, best - credit)
    return total


def test_missing_gradient_prefixes(monkeypatch):
    from cleverly.inference import _hidden as hidden

    d = _thin_frame()
    f = _mar_fit(d, weights="wt", id="Z")
    names = ("ey1", "ey0", "ey_obs")
    records = [f[n]._record for n in names]
    monkeypatch.setattr(hidden, "_CUT_BLOCK", 1)
    for g in [(1, -1, 0.4), (0.4, -1, 1), (-1, 1, -0.4), (1, 0.1), (1, -0.99), (0.5, 0.5)]:
        expected = _direct_gradient(records[: len(g)], g)
        e = _linear_risk(f, g)
        assert e._mar.gross == pytest.approx(expected, abs=1e-11, rel=1e-8)
        reverse = _linear_risk(f, g[::-1], names[: len(g)][::-1])
        assert reverse._mar.gross == e._mar.gross
    reverse = _mar_fit(
        d.iloc[::-1].reset_index(drop=True).assign(wt=lambda x: 37 * x.wt), weights="wt", id="Z"
    )
    assert _linear_risk(reverse, (1, -1, 0.4)).std_error == pytest.approx(
        _linear_risk(f, (1, -1, 0.4)).std_error, rel=1e-7
    )
    # Force several successive empty prefixes, raw zero, a tie, then one respondent.
    pop = records[0].population
    raw = pop.nodes[0].raw.copy()
    missing = np.flatnonzero(~np.isfinite(pop.outcome) & (pop.weights > 0))
    raw[missing[:4], 1] = [0, 1e-9, 1e-9, 2e-9]
    raw[missing[4:], 1] = 2.5e-9
    seen = np.flatnonzero((pop.nodes[0].taken == 1) & np.isfinite(pop.outcome) & (pop.weights > 0))
    raw[seen[0], 1] = 3e-9
    pop = replace(pop, nodes=(replace(pop.nodes[0], raw=raw),))
    parts = [
        replace(
            r,
            population=pop,
            residuals=(0.2 * r.residuals[0],),
            surface=replace(
                r.surface, sizes=(993, 1007), means=r.surface.means * 2, curve=4 * r.surface.curve
            ),
        )
        for r in records
    ]
    for g in [(1, -1, 0.4), (1, 0.1, -0.7)]:
        gross = hidden._linear_bound(parts, [r.surface for r in parts], list(g), 0.05)
        assert gross == pytest.approx(_direct_gradient(parts, g), abs=1e-11, rel=1e-8)


@pytest.mark.parametrize("covariate", [True, False])
def test_missing_gradient_three_arms(covariate):
    d = _thin_frame()
    idx = np.arange(len(d))
    split = np.where(d.W, idx % 3 == 0, idx % 3 != 0) if covariate else idx % 2 == 0
    d.loc[(d.A == 0) & split, "A"] = 2
    f = _mar_fit(d, ("ey",))
    names = ("ey[1.0]", "ey[0.0]", "ey[2.0]")
    weights = (1, -0.5, -0.5)
    e = _linear_risk(f, weights, names)
    assert e._mar.gross == pytest.approx(
        _direct_gradient([f[n]._record for n in names], weights), abs=1e-11, rel=1e-8
    )


def test_missing_gradient_readers():
    from cleverly.inference.multiplier import simultaneous_bands
    from cleverly.inference.results import estimate_covariance

    f = _mar_fit(_thin_frame())
    e = _linear_risk(f, (0.5, 0.5))
    original = replace(e, _mar=None)
    pair = {"a": e, "b": f["ey0"]}
    before = dict(pair, a=original)
    cov = estimate_covariance(pair, None)
    old = estimate_covariance(before, None)
    assert cov[0, 0] == pytest.approx(e.std_error**2)
    assert cov[0, 1] == old[0, 1] and cov[0, 0] > old[0, 0]
    a, b = [
        simultaneous_bands(x, band_scale="identity", random_state=1844529071)
        for x in (pair, before)
    ]
    assert a.critical_value == b.critical_value
    assert a.bands["a"][0] < b.bands["a"][0]
    assert e.ci[0] < original.ci[0]
    assert e.wald_test(e.ci[0]).pvalue == pytest.approx(0.05, abs=1e-8)
    assert _linear_risk(f, (0, 0))._mar is None


def test_missing_gradient_exact_law():
    from itertools import product

    w, a, r, y = np.array(list(product(range(2), repeat=4))).T
    pi = np.where(a * w, 0.65, 0.9)
    q = np.where(a * w, 0.22, 0.05)
    p = (
        np.where(w, 0.25, 0.75)
        * np.where(a, 0.4, 0.6)
        * np.where(r, pi, 1 - pi)
        * np.where(y, q, 1 - q)
    )
    weights = np.array([1.0, -1.0, 0.4])

    def functional(law):
        risks = np.zeros(3, dtype=law.dtype)
        for value in range(2):
            for arm in range(2):
                cell = (w == value) & (a == arm)
                seen = cell & (r == 1)
                mean = (law[seen] @ y[seen]) / law[seen].sum()
                risks[1 - arm] += mean * law[w == value].sum()
                risks[2] += mean * law[cell].sum()
        return risks @ weights

    residual = r * (y - q) / pi
    levels = np.array(
        [
            np.where(w, 0.22, 0.05) + a * residual / 0.4,
            0.05 + (1 - a) * residual / 0.6,
            q + residual,
        ]
    )
    curve = weights @ (levels - (levels @ p)[:, None])
    assert functional(p) == pytest.approx(weights @ (levels @ p))
    for i in range(len(p)):
        direction = np.eye(len(p))[i] - p
        assert functional(p + 1e-20j * direction).imag / 1e-20 == pytest.approx(
            curve[i], abs=1e-11, rel=1e-8
        )


def test_missing_gradient_split_note(missing_fit):
    names = ["ey1", "ey0"]
    e = missing_fit.contrast(lambda p: p[0] ** 2 + p[1], names)
    assert e._nonlinear_mar
    assert e._added or e._split_added
    assert e.bounds is None and e.components is None
    mapped = missing_fit.contrast(lambda p: p[0] ** 2 + p[1], names, transform=Transform.log())
    assert mapped._nonlinear_mar and mapped._added + bool(mapped._split_added) > 0
    assert replace(mapped).support == mapped.support
    assert mapped.support.label == _linear_risk(missing_fit, (1, 1)).support.label


def test_missing_gradient_saved_and_retargeted():
    from cleverly.estimators.serialize import dumps, loads

    f = _mar_fit(_thin_frame())
    loaded = loads(dumps(f))
    replay, _ = f.estimator.retarget(f.data, f.nuisance, estimands=f.config.estimands)
    for weights in ((1, 0.1), (1, -1, 0.4)):
        keys = ["ey1", "ey0", "ey_obs"][: len(weights)]
        a = _linear_risk(f, weights)
        b = _linear_risk(loaded, weights)
        c = smooth_contrast(
            replay,
            lambda p, weights=weights: p @ weights,
            keys,
            n=f.n,
            gradient=lambda p, weights=weights: np.array(weights),
        )
        assert a.ci == b.ci
        assert a._mar.gross == pytest.approx(c._mar.gross, abs=1e-11, rel=1e-7)
        assert a.inference == b.inference and a.support == b.support
