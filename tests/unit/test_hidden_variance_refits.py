"""The bootstrap reads curve spread. Bound and sensitivity replays retain supplements."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.interventions import Rule, Static


def _point_fit(repeats=1, bootstrap=0):
    rng = np.random.default_rng(334)
    n = 400
    frame = pd.DataFrame(
        {"A": rng.binomial(1, 0.5, n), "W": rng.normal(size=n), "Y": rng.binomial(1, 0.05, n)}
    )
    model = TMLE(
        cross_fit=repeats > 1,
        repeats=repeats,
        n_folds=3,
        n_bootstrap=bootstrap,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        interventions=[
            Static(0),
            Rule(lambda data: (data["W"] > 1.5).astype(float), name="rare", rule_kind="known"),
        ],
        estimands=None,
        simultaneous=False,
        random_state=0,
    )
    result = model.fit(frame, outcome="Y", treatment="A", covariates=["W"]).single()
    return model, result


def test_point_bootstrap_and_cached_targeting():
    model, result = _point_fit()
    key = "ate_regime[rare vs always 0]"
    full = result[key]
    assert full._added > full.variance > 0
    draw = model._bootstrap_point_estimates(result.data, None, result.config.estimands)
    assert draw[key] == pytest.approx((full.psi, np.sqrt(full.variance)))
    replay, _ = model.retarget(result.data, result.nuisance, estimands=result.config.estimands)
    assert replay[key]._added == pytest.approx(full._added)
    np.testing.assert_allclose(replay[key].influence_curve, full.influence_curve)


@pytest.mark.parametrize("rows", [400, 120])
def test_longitudinal_bootstrap_and_bound_replay(rows):
    from cleverly.longitudinal.estimator import _refit_bound
    from tests.unit.test_ipsi_e2e import (
        IPSI,
        LONGITUDINAL_NODES,
        TILTS,
        _quiet,
        longitudinal_learners,
        make_longitudinal,
    )

    frame, _ = make_longitudinal(n=400, seed=0)
    model = IPSI(TILTS, **longitudinal_learners(n_bootstrap=2))
    fit = _quiet(model.fit, frame.iloc[:rows], outcome="Y", **LONGITUDINAL_NODES)
    key = "ate_regimen[odds x2 vs natural course]"
    full = fit.estimates[key]
    from cleverly.inference.influence import bootstrap_line

    assert full._hidden > 0
    levels = [part.name for part in full.components]
    rebuilt = fit.contrast(lambda v: v[0] - v[1], levels)
    assert rebuilt._added == full._added
    assert rebuilt.bootstrap.diagnostic == full.bootstrap.diagnostic
    if rows == 120:
        assert full._added == full._hidden and full._flag
        assert "bootstrap_sd" in full.to_dict()
        assert "resampling cannot recover" in bootstrap_line(full)
        assert "cannot recover the variance added" in " ".join(str(fit.summary()).split())
    else:
        assert full._hidden_factor < 1.3 and full._added == 0
        assert not full.bootstrap.diagnostic and not full._flag
        assert "resampling cannot recover" not in bootstrap_line(full)
    draw = model._bootstrap_estimates(fit.data)
    assert draw[key] == pytest.approx((full.psi, np.sqrt(full.variance)))
    replay = _refit_bound(fit, fit.repeats[0], fit.config.g_bounds).estimates[key]
    assert replay._hidden == pytest.approx(full._hidden)
    assert replay._added == pytest.approx(full._added)
    assert replay.ci == pytest.approx(full.ci)


def test_cached_tilt_matches_fresh_curve_and_record():
    from tests.unit.test_missingness_tilt_targeted import _fit, _tilt_targets, tilt_module

    result = _fit(estimands=("ate",))
    repeat = result.repeats[0]
    cache = tilt_module.TiltInputs(result, repeat)
    for gamma in (0.0, 0.25):
        args = (
            result,
            repeat,
            [_tilt_targets(result)["ate"]],
            gamma,
            dict.fromkeys(result.data.arm_codes, 1.0),
        )
        fresh, ok = tilt_module.targeted_tilt_estimates(*args)
        reused, other_ok = tilt_module.targeted_tilt_estimates(*args, cache)
        assert ok and other_ok
        a, b = fresh["ate"], reused["ate"]
        np.testing.assert_array_equal(a.influence_curve, b.influence_curve)
        assert (a.psi, a._added, a.std_error, a.ci) == (b.psi, b._added, b.std_error, b.ci)
        for left, right in zip(a.components, b.components, strict=True):
            assert left._record is not None and left._record is right._record


def test_saved_record_refers_to_fitted_columns():
    from cleverly.estimators.serialize import dumps, loads
    from tests.unit.test_point_contrast_support import _fit

    fit = _fit()
    saved = loads(dumps(fit))
    for arm in saved["ate"].components:
        record = arm._record
        assert (
            record.population.nodes[0].bounded is saved.fluctuations["mean"].variance_mechanism.mean
        )
        for j, level in enumerate(saved.nuisance.propensity.arms):
            assert record.predictions.columns[j] is saved.nuisance.outcome.arms[level]
    assert saved["ate"].ci == fit["ate"].ci


@pytest.mark.usefixtures("without_arm_leverage")
def test_direct_arm_support_with_signed_weights():
    from tests.unit.test_riesz_direct import _arm_law, _fit
    from tests.unit.test_riesz_hidden_variance import _studied_mar
    from tests.unit.test_riesz_mar import _direct_ate

    original = _fit(_arm_law(400, 1, 4)[0])
    assert all(member.alpha_star.min() < 0 for member in original.nuisance.riesz.members)
    for short in (original, _direct_ate.__wrapped__()):
        assert short["ate"].support.label == "experimental"
    # At ten folds the steeper propensity gives signed weights in both arms.
    fit = _fit(_arm_law(400, 1, 6)[0], n_folds=10)
    assert all(member.alpha_star.min() < 0 for member in fit.nuisance.riesz.members)
    mar = _studied_mar()
    for result, row in ((fit, "RZ01"), (mar, "RZ02")):
        estimate = result["ate"]
        assert (estimate.support.label, estimate.support.row) == ("supported", row)


def test_single_decision_bootstrap():
    _, fit = _point_fit(bootstrap=4)
    reported = fit["ate_regime[rare vs always 0]"]
    rebuilt = fit.contrast(lambda v: v[0] - v[1], ["ey_regime[rare]", "ey_regime[always 0]"])
    assert rebuilt._added > 0 and not rebuilt._flag
    assert reported.bootstrap.diagnostic and rebuilt.bootstrap.diagnostic
    assert "bootstrap_sd" in rebuilt.to_dict()


def test_policy_bootstrap_reason():
    from cleverly._summary.vocabulary import BOOTSTRAP_DIAGNOSTIC

    _, fit = _point_fit(bootstrap=4)
    summary = fit["ate_regime[rare vs always 0]"].bootstrap
    note = BOOTSTRAP_DIAGNOSTIC["hidden_variance"].format(names="this row")
    assert note in " ".join(str(summary.summary()).split())


@pytest.mark.parametrize("repeats, count", [(1, 0), (1, 1), (3, 1), (3, 2)])
def test_dropped_supplement(repeats, count):
    from dataclasses import replace

    from cleverly.inference import Transform
    from cleverly.inference.influence import _DROPPED_REASON
    from cleverly.inference.results import transform_estimate

    _, fit = _point_fit(repeats)
    key = "ate_regime[rare vs always 0]"
    draws = []
    for index, draw in enumerate(fit._repeats):
        source = draw.estimates[key]
        assert source._added and not source._flag
        if index >= count:
            source = replace(source, components=None)
        draws.append(replace(draw, estimates={**draw.estimates, key: source}))
    fit = replace(
        fit, _repeats=tuple(draws), estimates=draws[0].estimates if repeats == 1 else fit.estimates
    )
    transform = Transform("double", lambda x: 2 * x, lambda x: x / 2, lambda x: 2)
    for mapping in (None, transform):
        derived = fit.contrast(lambda v: 2 * v[0], [key], transform=mapping)
        assert not derived._added and not derived._flag
        assert derived.support.label == "experimental"
        assert derived.support.reason.count(_DROPPED_REASON) == (2 * count >= repeats)
    mapped = transform_estimate(source, transform, cluster=None)
    assert mapped.support.label == source.support.label
    assert (_DROPPED_REASON in mapped.support.reason) == bool(source._added)


def test_static_split_skew():
    from sklearn.linear_model import LogisticRegression

    from cleverly.inference import implied_correlation

    rng = np.random.default_rng([78, 0])
    x, z = rng.normal(size=(1000, 2)).T
    a = rng.binomial(1, 0.5, 1000)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-2 + 3 * x + 1.5 * z))))
    f = (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=True,
            n_folds=5,
            repeats=3,
            simultaneous=False,
            random_state=0,
        )
        .fit(
            pd.DataFrame({"A": a, "Y": y, "X1": x, "X2": z}),
            outcome="Y",
            treatment="A",
            covariates=["X1", "X2"],
        )
        .single()
    )
    e = f.estimates["ate"]
    for r in f._repeats:
        p = r.estimates["ate"]
        rho = implied_correlation(
            p._default_variance(), *map(p._arm_variance, p._difference_arms())
        )

        assert rho > 0.3 and p._mover_arms() is None and p._added == 0
    assert e.support.label == "supported" and e.reads_skew_t
    assert e.ci[1] > e.psi + 1.96 * e.std_error
    for endpoint in e.ci:
        assert e.wald_test(null=endpoint).pvalue == pytest.approx(0.05, abs=1e-10)


def test_direct_median_band():
    from cleverly.inference.multiplier import simultaneous_bands
    from tests.studies import correlated_contrast_interval as c

    data, _, _, cov, q, g, kw, known = c._point(
        "hidden_side", np.random.default_rng([3340018, 5]), 6000
    )
    f = (
        TMLE(
            outcome_learner=q,
            treatment_learner=g,
            cross_fit=True,
            n_folds=2,
            repeats=3,
            simultaneous=False,
            random_state=0,
            **kw,
        )
        .fit(data, outcome="Y", treatment="A", covariates=list(cov), **known)
        .single()
    )
    k = next(n for n in f.estimates if n.startswith("ate"))
    e = f.estimates[k]
    other = next(v for n, v in f.estimates.items() if n != k)
    band = simultaneous_bands({k: e, other.name: other}, random_state=1)
    assert 0.0035 < e.std_error < 0.0037
    assert 2.19 < band.critical_value < 2.21
    assert e.variance == f.covariance([k])[0, 0]
    from cleverly.inference.multiplier import median_bands

    combined = {k: e, other.name: other}
    draws = [{name: r.estimates[name] for name in combined} for r in f._repeats]
    repeated = median_bands(draws, combined, random_state=1)
    for report in (band, repeated):
        np.testing.assert_allclose(
            report.bands[k],
            np.tanh(
                np.arctanh(e.psi)
                + np.array([-1.0, 1.0])
                * (report.critical_value * e.std_error + e.residual_margin)
                / (1 - e.psi**2)
            ),
            atol=1e-13,
            rtol=1e-10,
        )
    assert repeated.critical_value == np.median(repeated.draw_critical_values)


def test_signed_remainder():
    from itertools import product

    for perturbed in (False, True):
        mean = second = error = target = 0.0
        for s, a, y in product((0, 1), repeat=3):
            risk = 0.1 if s else 0.2
            prob = (0.05 if s else 0.95) * (0.1 if a else 0.9) * (risk if y else 1 - risk)
            g0 = 0.1 if s else 0.9
            g = g0 + (0.04 if perturbed else 0.0)
            r = risk + 0.03 if perturbed else risk
            never = 0.195
            x = (a == s) * y / g - (a == 0) * y / 0.9
            correction = r * ((a == s) - g) / g - never * ((a == 0) - 0.9) / 0.9
            mean += prob * (x - correction)
            second += prob * (x - correction) ** 2
            error += prob * (g0 - g) * (risk - r) / g
            target += prob * (risk - risk)
        assert mean - target == pytest.approx(error, abs=1e-13, rel=1e-10)
        if perturbed:
            assert error > 0
        else:
            assert second - mean**2 == pytest.approx(
                0.05 * 0.1 * 0.9 / 0.09 + 0.05 * 0.95 * 0.1**2 / 9, abs=1e-13, rel=1e-10
            )


@pytest.mark.parametrize("form", ["targeted", "one_step"])
def test_reduced_keys(monkeypatch, form):
    from cleverly.estimators import AdaptiveIPTW
    from cleverly.interventions import Stochastic
    from tests.studies import adaptive_iptw_laws as laws

    saved = []
    original = AdaptiveIPTW._assemble

    def capture(self, data, nu, solved, *args):
        saved.extend(solved)
        return original(self, data, nu, solved, *args)

    monkeypatch.setattr(AdaptiveIPTW, "_assemble", capture)
    i = 13
    r = np.random.default_rng([39633, i])
    n = 1800
    S = r.binomial(1, 0.12, n)
    X = r.uniform(-1, 1, n)
    g = 0.12 + 0.06 * X
    A = r.binomial(1, g)
    Y = r.binomial(1, np.where(S, 0.03 + 0.3 * (X > 0.6), 0.22))

    def pol(v, name):
        def p(w):
            u = np.where(np.asarray(w["S"]), v, 0.15)
            return np.column_stack([1 - u, u])

        return Stochastic(p, name=name, density_kind="known")

    f = (
        AdaptiveIPTW(
            reduced_outcome_learner=laws.DesignBasisGLM(1),
            form=form,
            n_folds=5,
            cross_fit=True,
            random_state=i,
            simultaneous=False,
            interventions=[pol(0.1, "l"), pol(0.9, "h")],
        )
        .fit(
            pd.DataFrame({"Y": Y, "A": A, "X": X, "S": S}),
            treatment="A",
            outcome="Y",
            covariates=["S", "X"],
            treatment_probabilities=np.column_stack([1 - g, g]),
        )
        .single()
    )

    e = next(v for k, v in f.estimates.items() if k.startswith("ate"))
    assert e._added > 0
    curve = np.zeros(n)
    for key in saved:
        spec = key.spec
        record = e._adaptive_pair[1 - int(spec.owner)]
        column = np.argmax(spec.arm_weights[0])
        G = key.mechanism if form == "targeted" else key.mechanism_initial
        R = key.regression if form == "targeted" else key.regression_initial
        p = record.chances[:, column]
        load = (column == A) * (p * Y - R) / G
        np.testing.assert_allclose(record.load[:, column], load, rtol=1e-10, atol=1e-13)
        np.testing.assert_array_equal(record.effective[:, column], G)
        np.testing.assert_array_equal(record.prediction[:, column], key.regression_initial)
        curve += (1 if spec.owner else -1) * (load + R)
    np.testing.assert_allclose(e.influence_curve, curve - e.psi, rtol=1e-10, atol=1e-13)
    expected = {"targeted": 9.875244234324175e-5, "one_step": 9.55147265191368e-5}
    assert e._added == pytest.approx(expected[form], rel=1e-10, abs=1e-13)


@pytest.mark.filterwarnings("ignore:.*ill-conditioned.*:scipy.linalg.LinAlgWarning")
@pytest.mark.parametrize(
    "mode", ["stochastic", "strata", "weight", "scaled", "cluster", "constant", "none"]
)
def test_policy_replay(mode):
    from cleverly.estimators import AdaptiveIPTW
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.interventions import Stochastic
    from tests.studies import adaptive_iptw_laws as laws

    form, i, n = "targeted", 4, 4000
    rng = np.random.default_rng([3533, n, i])
    S = rng.binomial(1, 0.05, n)
    A = rng.binomial(1, 0.1, n)
    Y = rng.binomial(1, np.where(S, 0.1, 0.2))
    X = rng.normal(size=n)
    g = np.tile([0.9, 0.1], (n, 1))
    opts = {
        "random_state": i,
        "cross_fit": True,
        "n_folds": 5,
        "form": form,
        "simultaneous": False,
        "reduced_outcome_learner": laws.DesignBasisGLM(1),
    }
    kw = {"treatment_probabilities": g}
    rule = Rule(lambda w: np.asarray(w["S"]).astype(int), name="d", rule_kind="known")
    if mode == "none":
        rule = Rule(lambda w: np.zeros(len(w)), name="d", rule_kind="known")
    if mode == "constant":
        Y[A == 1] = 0
    if mode == "cluster":
        kw.update(id="id")
    if mode == "strata":
        kw.update(strata=["Z"])
    if mode == "stochastic":

        def density(w):
            p = np.where(np.asarray(w["S"]), 0.9, 0.01)
            return np.column_stack([1 - p, p])

        rule = Stochastic(density, name="s", density_kind="known")
    w = np.where((A == 1) & (S == 1), 0.0, 1.0)
    if mode in ("weight", "scaled"):
        kw.update(weights="w", mechanism_law="target")
        if mode == "scaled":
            w *= 100
    f = pd.DataFrame(
        {"Y": Y, "A": A, "S": S, "X": X, "id": np.arange(n) // 4, "w": w, "Z": (X > 0).astype(int)}
    )
    est = AdaptiveIPTW(interventions=[Static(0, name="never"), rule], **opts)
    result = est.fit(
        f,
        outcome="Y",
        treatment="A",
        covariates=["S", "X"] + (["Z"] if mode == "strata" else []),
        **kw,
    ).single()

    restored = loads(dumps(result))
    diff = {k: v for k, v in result.estimates.items() if k.startswith("ate")}
    k = next(iter(diff))
    item = diff[k]
    for name, v in diff.items():
        assert restored[name]._added == v._added
    if mode in ("cluster", "constant", "none"):
        assert not item._adaptive_checked and not item._added
        return
    assert item._adaptive_checked
    if mode == "stochastic":
        assert item._added == pytest.approx(2.6287897286818297e-5, rel=1e-10, abs=1e-13)
        rr, _ = est.retarget(
            result.data, result.nuisance, estimands=["ate_regime"], g_bounds=(0.2, 0.8)
        )
        assert rr[k]._added == pytest.approx(2.2841931773441793e-5, rel=1e-10, abs=1e-13)
        back, _ = est.retarget(result.data, result.nuisance, estimands=["ate_regime"])
        assert back[k]._added == item._added
        names = [x for x in restored.estimates if x.startswith("ey")]
        assert restored.contrast(lambda v: v[1] - v[0], names)._added == item._added
        for changed in (
            {"reference_df": 3.0},
            {"curve_t_reference": True},
            {"n_clusters": 50},
            {"inference": "estimated_mechanism_plugin"},
        ):
            from dataclasses import replace

            other = replace(item, **changed)
            assert not other._adaptive_checked and not other._added
        conditional = replace(item, inference="estimated_weight_plugin")
        assert conditional._adaptive_checked and conditional._added == item._added
        for fn in [lambda v: v[1] - v[0] + 1e-5, lambda v: 2 * (v[1] - v[0])]:
            assert not restored.contrast(fn, names)._adaptive_checked
    elif mode == "strata":
        np.testing.assert_allclose(
            sorted(x._added for x in diff.values()),
            [2.8212442976706257e-5, 8.854452333023953e-5, 9.087037976722398e-5],
            rtol=1e-10,
            atol=1e-13,
        )
    else:
        assert item._added == pytest.approx(0.0005077763881757461, rel=1e-10, abs=1e-13)


def test_single_name_leveraged_median():
    from tests.unit.test_policy_ratio_interval import _paf

    fit = _paf(True, 3)
    for name in ("par", "paf"):
        item = fit[name]
        assert item._split_added and item.leverage.multiplier > 1
        assert fit.covariance([name])[0, 0] == item.variance
