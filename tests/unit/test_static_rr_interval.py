"""Analytic limits of binary static arm ratios."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, t
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.inference import interval_reference
from cleverly.inference.influence import median_estimates, ratio_estimates


def _atoms(reverse=False):
    a, y = np.array([[1, 1, 0, 0], [1, 0, 1, 0]])
    w = np.array([190, 10, 1782, 18])
    one = a * (y - 0.95) / 0.1
    zero = (1 - a) * (y - 0.99) / 0.9
    d = one / 0.95 - zero / 0.99
    assert w @ d == pytest.approx(0, abs=1e-12)
    for j in (2, 3):
        expected = sum(
            g * (sign / (g * p)) ** j * (p * (1 - p) ** j + (1 - p) * (-p) ** j)
            for g, p, sign in ((0.1, 0.95, 1), (0.9, 0.99, -1))
        )
        assert w @ d**j / 2000 == pytest.approx(expected)
    x = (0.95, np.repeat(one, w))
    z = (0.99, np.repeat(zero, w))
    if reverse:
        x, z = z, x
    e = ratio_estimates(*x, *z, n=2000, rule_widened=False)["rr"]
    np.testing.assert_allclose(e.influence_curve, np.repeat(-d if reverse else d, w))
    return e


def _expected(e):
    z = norm.isf(e.alpha / 2)
    q = t.isf(e.alpha / 2, e.effective_df) if e.effective_df is not None else z
    s = np.sqrt(e.variance)
    shift = (2 * z * z + 1) * e.acceleration
    return np.exp(
        np.log(e.psi)
        + np.array([-1, 1]) * (s * (q + np.maximum(0, [-shift, shift])) + e.residual_margin)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_atoms(reverse):
    e = replace(_atoms(reverse), deciding_df=198.0)
    u = e.influence_curve - e.influence_curve.mean()
    assert e.acceleration == pytest.approx(sum(u**3) / (6 * sum(u**2) ** 1.5))
    assert e.variance == pytest.approx(sum(u**2) / (2000 * 1999))
    assert e.psi == pytest.approx((0.95 / 0.99) ** (-1 if reverse else 1))
    assert e.effective_df == 198
    assert e.wald_test()._static_rr and e.wald_test().summary()
    assert e.ci == pytest.approx(_expected(e))
    old = replace(e, _static_rr=False)
    side = int(not reverse)
    assert e.ci[side] == old.ci[side]
    assert e.ci[1 - side] != old.ci[1 - side]


def _frame():
    rng = np.random.default_rng([3532, 0, 2])
    w = rng.binomial(1, 0.5, 8000)
    a = rng.binomial(1, 0.0125, 8000)
    y = rng.binomial(1, np.where(a, 0.95, 0.99))
    i = np.arange(len(a))
    return pd.DataFrame(
        {
            "W": w,
            "A": a,
            "Y": y,
            "row": i,
            "c": i // 4,
            "w": (i % 7 != 0).astype(float),
            "v": 100.0 * (i % 7 != 0),
        }
    )


def _fit(frame=None, targets=("ey", "rr", "or"), options=None, learner=None, **kwargs):
    def lr():
        return LogisticRegression(C=1e6, max_iter=500)

    estimator = TMLE(
        outcome_learner=lr() if learner is None else learner,
        treatment_learner=lr(),
        random_state=2,
        n_folds=5,
        estimands=targets,
        simultaneous=False,
        **kwargs,
    )
    return estimator.fit(
        _frame() if frame is None else frame,
        outcome="Y",
        treatment="A",
        covariates=["W", "S"] if frame is not None and "S" in frame else ["W"],
        **(options or {}),
    ).single()


@pytest.mark.parametrize("repeats", [1, 3])
def test_native_and_saved(repeats):
    fit = _fit(repeats=repeats)
    e = fit["rr"]
    if repeats == 1:
        assert e.support.row == "T02.binary"
    assert e.ci == pytest.approx((0.9538593, 1.0193289) if repeats == 1 else (0.9508938, 1.0187372))
    for obj in (fit, loads(dumps(fit)), loads(dumps(_fit(targets=("ey",), repeats=repeats)))):
        for sign, keys in [(1, ("ey[1]", "ey[0]")), (-1, ("ey[0]", "ey[1]"))]:
            r = obj.ratio(*keys, name="named")
            assert r.support.label == e.support.label == "supported"
            assert r.inference == e.inference
            np.testing.assert_allclose(r.influence_curve, sign * e.influence_curve)
            assert r.ci == pytest.approx(e.ci if sign == 1 else 1 / np.array(e.ci[::-1]))
            assert r.pvalue == pytest.approx(e.pvalue)
    for alpha in (0.2, 0.1, 0.05, 0.01, 0.001):
        m = replace(e, alpha=alpha)
        assert m.ci == pytest.approx(_expected(m))
        for endpoint, sign in zip(m.ci, (-1, 1), strict=True):
            assert m.wald_test(endpoint + sign * 1e-7).pvalue < alpha
            assert m.wald_test(endpoint - sign * 1e-7).pvalue > alpha
    if repeats == 1:
        assert e.pvalue == pytest.approx(0.57864348)


@pytest.mark.parametrize("sign", [-1, 1])
def test_boundary(sign):
    e = _atoms()
    assert e.effective_df is None
    cut = e.std_error / 2
    for a, on in [
        (0, False),
        (np.nextafter(cut, 0), False),
        (cut, False),
        (np.nextafter(cut, np.inf), True),
    ]:
        object.__setattr__(e, "acceleration", sign * a)
        object.__setattr__(e, "small_sample_df", None)
        assert e.interval_scale == ("log_skew_t" if on else "log")
        assert e.effective_df is None
    for v in (0.0, -1.0, np.nan):
        assert replace(e, variance=v).interval_scale == "log"


def test_split():
    e = _atoms()

    def draw(x, s):
        return {"rr": replace(e, psi=np.exp(x), log_psi=x, variance=s * s)}

    draws = [draw(-0.1, 0.3), draw(-0.04, 0.01), draw(-0.03, 0.02)]
    m = median_estimates(draws)["rr"]
    np.testing.assert_array_equal(m.influence_curve, e.influence_curve)
    assert m.variance == pytest.approx(0.02**2 + 0.01**2)
    assert draws[0]["rr"].interval_scale == "log"
    assert m.interval_scale == "log_skew_t"
    assert m.ci == pytest.approx(_expected(m))


def test_weights():
    for weight in ("w", "v"):
        fit = _fit(options={"weights": weight})
        assert fit["rr"].ci == pytest.approx((0.9444851, 1.0210736))
        data, nuisance = fit.data, fit.repeats[0].nuisance
        replay, _ = fit.estimator.retarget(data, nuisance, estimands=("rr",))
        assert replay["rr"].ci == pytest.approx(fit["rr"].ci, rel=1e-10)
        raw, _ = fit.estimator._retarget_draw(data, nuisance, estimands=("rr",))
        assert raw["rr"].ci[0] == pytest.approx(0.9454576)


def test_score():
    e = _atoms()
    m = replace(e, rule_widened=True, score_offset=0.01)
    assert m.residual_margin == pytest.approx(0.01)
    assert m.ci == pytest.approx(_expected(m))


def test_endpoint():
    e = _atoms()
    off = replace(e, variance=1.0)
    assert interval_reference(
        off, std_error=e.std_error, influence_curve=e.influence_curve
    ).lower == pytest.approx(_expected(e)[0])
    assert interval_reference(e, std_error=1.0).interval_scale == "log"
    symmetric = np.tile([-1.0, 1.0], e.n // 2)
    assert (
        interval_reference(e, std_error=e.std_error, influence_curve=symmetric).interval_scale
        == "log"
    )
    assert (
        interval_reference(
            replace(e, influence_curve=symmetric),
            std_error=e.std_error,
            influence_curve=e.influence_curve,
        ).interval_scale
        == "log_skew_t"
    )


def test_exclusions():
    from tests.unit import test_replicate_weights as rw

    frame, design = rw._brr_frame()
    fit = rw._fit(rw._tmle(estimands=("ey", "rr")), rw._data(frame, replicates=design))
    for e in (fit["rr"], fit.ratio("ey[1]", "ey[0]")):
        assert e.replicate is not None and e.interval_scale == "log"
    for column, repeats in (("c", 1), ("row", 1), ("row", 3)):
        r = _fit(options={"id": column}, repeats=repeats)
        for m in (r["rr"], r.ratio("ey[1]", "ey[0]")):
            assert m.interval_scale == "log"
            assert not m._static_rr
        if column == "row" and repeats == 1:
            assert r["rr"].ci == pytest.approx((0.9666119, 1.0191918))
    for change in ({"reference_df": 10.0}, {"curve_t_reference": True}):
        assert replace(_atoms(), **change).interval_scale == "log"


def test_withheld():
    from cleverly.exceptions import CapabilityError, DataError

    for status in ("working_mechanism_plugin", "generated_design_plugin"):
        diagnostic = replace(_atoms(), inference=status)
        assert not diagnostic.supplies_inference
        assert diagnostic.interval_scale == "log"
        assert diagnostic.plugin_interval == replace(diagnostic, _static_rr=False).plugin_interval
    frame = _frame()
    frame.loc[frame.A == 1, "Y"] = 1
    e = _fit(frame, targets=("rr",))["rr"]
    assert e.psi == pytest.approx(1.010617)
    assert e.inference == "constant_arm_cell_plugin"
    assert not e.supplies_inference and np.isnan(e.plugin_interval).all()
    with pytest.raises(DataError):
        _fit(frame.assign(Y=1))
    with pytest.raises(CapabilityError):
        _fit(cv_evaluation=True)
    f = _fit(targeting_scheme="fold", targets=("rr",))["rr"]
    assert f.inference == "separated_score_plugin" and f.interval_scale == "log"
    fit = _fit(max_iter=1, step_bound=1e-8, step_search=False, targets=("rr",))
    assert not fit.repeats[0].fluctuations["mean"].converged
    stopped = fit["rr"]
    assert stopped.support.label == "experimental"
    assert stopped.inference == "influence_curve"
    assert stopped.ci == pytest.approx(_expected(stopped))


def test_custom():
    r = _fit(targets=("ey", "rr", "or", "ate"))
    custom = r.contrast(
        lambda p: p[0] / p[1],
        ["ey[1]", "ey[0]"],
        scale="ratio",
        name="rr",
        gradient=lambda p: np.array([1 / p[1], -p[0] / p[1] ** 2]),
    )
    assert custom.interval_scale == r["or"].interval_scale == "log"
    assert custom.ci == pytest.approx(replace(r["rr"], _static_rr=False).ci)
    assert r["rr"]._added == 0
    assert not r["rr"].skew_interval
    assert r["rr"].summary() and repr(r) and r.to_frame() is not None


def test_multi():
    d = _frame()
    d.loc[(d.A == 0) & (d.row % 2 == 0), "A"] = 2
    fit = _fit(d, targets=("ey", "rr"))
    for i, j in [(1.0, 2.0), (2.0, 1.0)]:
        r = fit.ratio(f"ey[{i}]", f"ey[{j}]")
        assert r.interval_scale == "log_skew_t"
        assert r.ci == pytest.approx(_expected(r))


def test_strata():
    d = _frame()
    both = pd.concat([d.assign(S=0), d.assign(S=1)], ignore_index=True)
    fit = _fit(both, targets=("rr",), options={"strata": ["S"]})
    for e in fit.estimates.values():
        assert e.interval_scale == "log_skew_t"
        u = e.influence_curve[e.influence_curve != 0]
        u = u - u.mean()
        assert e.acceleration == pytest.approx(np.sum(u**3) / (6 * np.sum(u**2) ** 1.5))
        assert e.ci == pytest.approx(_expected(e))


def test_readers(monkeypatch):
    from cleverly.sensitivity import evalue, marginal_sensitivity_bounds, omitted_variable_bounds
    from cleverly.sensitivity.evalue import _evalue_for_limit
    from cleverly.validation import CoverageStudy, refute

    fit = _fit()
    e = fit["rr"]
    from cleverly.exceptions import CapabilityError

    with pytest.raises(CapabilityError):
        omitted_variable_bounds(fit, estimand="rr", cf_y=0.0, cf_d=0.0)
    from cleverly.sensitivity import marginal

    calls = []

    def capture(est, **kw):
        endpoint = replace(
            est,
            psi=kw["psi"],
            log_psi=np.log(kw["psi"]),
            variance=kw["std_error"] ** 2,
            influence_curve=kw["influence_curve"],
        )
        calls.append(_expected(endpoint))
        return interval_reference(est, **kw)

    monkeypatch.setattr(marginal, "bound_limits", capture)
    for row in marginal_sensitivity_bounds(fit, [1.0, 1.1], estimand="rr").rows:
        assert (row.lower_limit, row.upper_limit) == pytest.approx(
            (calls.pop(0)[0], calls.pop(0)[1])
        )
    shifted = replace(e, psi=1.1, log_psi=np.log(1.1))
    value = evalue(replace(fit, estimates={"rr": shifted}), estimand="rr")
    assert value.limit == pytest.approx(_evalue_for_limit(shifted.ci[0], above_null=True))

    class Fixed:
        def fit(self, frame, **kwargs):
            return fit

    study = CoverageStudy(
        dgp=lambda n, seed: (fit.data, {"rr": 0.96}),
        estimator=Fixed,
        n=e.n,
        n_replicates=3,
        seed=5,
        estimands=("rr",),
    ).run()
    assert study["rr"].coverage == 1.0
    assert refute(fit, estimand="rr", tests=("subset",), n_replicates=3).tests


def test_tilt():
    from cleverly.sensitivity import missingness_tilt

    d = _frame()
    d["R"] = (d.row % 11 != 0).astype(int)
    d.loc[d.R == 0, "Y"] = np.nan
    fit = _fit(d, options={"delta": "R"}, targets=("rr",), missingness_learner=LogisticRegression())
    table = missingness_tilt(fit, [0.0, 1.0], estimands=["rr"]).to_frame()
    assert table.iloc[0].ci_lower == pytest.approx(fit["rr"].ci[0])
    assert table.iloc[1].ci_lower != table.iloc[0].ci_lower
    from cleverly.sensitivity.missingness import _targeted_tilt, _tilt_targets

    moved = _targeted_tilt(fit, list(_tilt_targets(fit).values()), 1.0, {0.0: 1.0, 1.0: 1.0})["rr"]
    assert moved.acceleration != fit["rr"].acceleration
    assert moved.std_error != fit["rr"].std_error
    assert moved.ci == pytest.approx(_expected(moved))
    assert table.iloc[1].ci_lower == pytest.approx(moved.ci[0])


def test_generated():
    rng = np.random.default_rng(39522)
    original = _atoms()
    for i in range(2000):
        sign = (-1) ** i
        x = rng.uniform(-1, 1)
        s = rng.uniform(0.005, 0.08)
        e = replace(
            original,
            psi=np.exp(x),
            log_psi=x,
            variance=s * s,
            influence_curve=sign * original.influence_curve,
            rule_widened=True,
            score_offset=rng.uniform(0.001, 0.01),
            _static_rr=i % 4 < 2,
        )
        old = replace(e, _static_rr=False)
        assert e.ci[0] <= old.ci[0] <= old.ci[1] <= e.ci[1]
        if not e._static_rr:
            assert e.ci == old.ci
        wide = replace(e, alpha=0.01)
        assert wide.ci[0] <= e.ci[0] <= e.ci[1] <= wide.ci[1]
        null = (wide.ci[i % 2] + e.ci[i % 2]) / 2
        assert 0.01 < e.wald_test(null).pvalue < 0.05


def test_plots():
    pytest.importorskip("matplotlib")
    from matplotlib import pyplot as plt

    from cleverly.plotting import forest

    fit = _fit()
    for item in (fit, fit.ratio("ey[1]", "ey[0]")):
        fig = forest(item)
        coords = [
            segment[:, 0]
            for ax in fig.axes
            for obj in ax.collections
            if hasattr(obj, "get_segments")
            for segment in obj.get_segments()
            if len(segment) == 2
        ]
        assert any(np.allclose(x, fit["rr"].ci) for x in coords)
        plt.close(fig)


def test_bootstrap():
    from cleverly.inference.bootstrap import bca_interval

    fit = _fit(n_bootstrap=12)
    e = fit["rr"]
    for saved in (fit, loads(dumps(fit))):
        m = saved["rr"]
        assert m.interval_scale == "log_skew_t"
        np.testing.assert_array_equal(e.bootstrap.draws, m.bootstrap.draws)
        assert m.bootstrap.ci == pytest.approx(np.quantile(m.bootstrap.draws, [0.025, 0.975]))
        limits = fit.bootstrap.interval(
            "rr", e.alpha, interval="bca", estimate=e.psi, acceleration=e.acceleration
        )
        assert limits.ci == pytest.approx(
            bca_interval(e.bootstrap.draws, e.psi, e.acceleration, e.alpha)[:2]
        )


def test_union():
    from cleverly.inference.policy import PolicyVariance

    e = _atoms()
    for factor in (1.05, 1.6, 100.0):
        v = e.variance * factor
        record = PolicyVariance(None, np.ones(1), e.variance, v)
        m = replace(e, variance=v, policy=record)
        old = replace(m, _static_rr=False)
        if factor == 100.0:
            assert m.interval_scale == "log" and m.ci == old.ci
            continue
        assert m.interval_scale == "log_skew_t"
        assert m.ci == pytest.approx((min(old.ci[0], e.ci[0]), old.ci[1]))
        for x, sign in zip(m.ci, (-1, 1), strict=True):
            assert m.wald_test(x + sign * 1e-7).pvalue < m.alpha
            assert m.wald_test(x - sign * 1e-7).pvalue > m.alpha


def _wide(e):
    assert e.supplies_inference and e.interval_scale == "log_skew_t"
    assert e.ci == pytest.approx(_expected(e))


def test_routes():
    """Every route that rebuilds the estimate keeps the target it belongs to."""
    from cleverly.estimators.iptw import AdaptiveIPTW

    rng = np.random.default_rng(39531)
    n = 4000
    d = pd.DataFrame({"W": rng.binomial(1, 0.5, n), "A": rng.binomial(1, 0.12, n)})
    d["Y"] = rng.binomial(1, np.where(d.A, 0.93, 0.985)).astype(float)
    d["S"] = np.arange(n) % 2
    _wide(_fit(d.drop(columns="S"), targets=("rr",), targeting_scheme="fold")["rr"])
    for level in (0.0, 1.0):
        e = (
            TMLE(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                intermediate_learner=LogisticRegression(),
                random_state=2,
                n_folds=5,
                estimands=("rr",),
                simultaneous=False,
            )
            .fit(d, outcome="Y", treatment="A", covariates=["W"], intermediate="S")[level]
            .estimates["rr"]
        )
        _wide(e)
    known = AdaptiveIPTW(
        outcome_learner=LogisticRegression(),
        estimands=("rr",),
        random_state=2,
        n_folds=5,
        simultaneous=False,
    ).fit(
        d,
        outcome="Y",
        treatment="A",
        covariates=["W", "S"],
        strata=["S"],
        treatment_probabilities=np.column_stack([np.full(n, 0.88), np.full(n, 0.12)]),
    )
    assert len(known.single().estimates) == 3
    for e in known.single().estimates.values():
        _wide(e)
    d["certain"] = (d.Y == 0).astype(int)
    d["second"] = ((rng.random(n) < 0.5) | (d.Y == 0)).astype(int)
    d["chance"] = np.where(d.certain == 1, 1.0, 0.5)
    d["X"] = np.where(d.second == 1, d.W, np.nan)
    _wide(
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            phase_one_learner=LinearRegression(),
            estimands=("rr",),
            random_state=2,
            n_folds=5,
            simultaneous=False,
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["S", "X"],
            phase_two="second",
            phase_one=["S"],
            sampling_probability="chance",
            certain="certain",
        )
        .single()["rr"]
    )


@pytest.mark.parametrize("repeats", [1, 3])
def test_other_ratios(repeats):
    from cleverly.sensitivity._limits import bound_limits

    fit = _fit(targets=("ey", "or"), repeats=repeats)
    assert not fit["or"]._static_rr
    odds = fit.ratio("ey[1]", "ey[0]", kind="or")
    assert not odds._static_rr and odds.interval_scale == "log" and odds.ci == fit["or"].ci
    costs = _fit(
        _frame().assign(Y=lambda x: 1.0 + x.Y + 0.01 * x.W),
        targets=("ey",),
        q_bounds=(0.9, 2.1),
        learner=LinearRegression(),
        repeats=repeats,
    ).ratio("ey[1]", "ey[0]")
    assert not costs._static_rr and costs.interval_scale == "log"
    # A withheld interval's diagnostic bound keeps the ordinary reading.
    withheld = replace(_atoms(), inference="constant_arm_cell_plugin")
    read = bound_limits(withheld)
    assert (read.interval_scale, read.lower, read.upper) == (
        "log",
        *replace(_atoms(), _static_rr=False).ci,
    )
