"""Finite populations, refit accounting and the public interval check."""

import inspect
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from joblib import parallel_config
from scipy.special import logit
from scipy.stats import binom, binomtest, t
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly.estimators import CTMLE, TMLE, AdaptiveIPTW
from cleverly.estimators.serialize import _saved_result_classes, dumps, loads
from cleverly.exceptions import CapabilityError, CostWarning, DataError
from cleverly.validation import interval_check as ic
from tests.unit._capability_sweep_support import KINDS

ROLES = {"outcome": "Y", "treatment": "A", "covariates": ["X"]}


def _data(n=300):
    r = np.random.default_rng(57)
    x = r.normal(size=n)
    a = r.binomial(1, 0.5 + 0.2 * np.sign(x))
    return pd.DataFrame({"X": x, "A": a, "Y": r.binomial(1, 0.3 + 0.2 * a)})


def _fit(data, names=("ate",), design=None, **kwargs):
    settings = {
        "cross_fit": False,
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 77,
    }
    settings.update(kwargs)
    if design and "treatment_probabilities" in design:
        settings.pop("treatment_learner")
    return TMLE(estimands=names, **settings).fit(data, **(ROLES | (design or {}))).single()


@pytest.mark.parametrize("k", [2, 3])
def test_truth(k):
    data = _data()
    data["A"] = np.arange(len(data)) % k
    fit = _fit(data, ("ey", "ate", "att", "atc", "rr", "or"))
    g = (
        np.array([[0.2, 0.8], [0.7, 0.3]])
        if k == 2
        else np.array([[0.2, 0.6, 0.2], [0.5, 0.1, 0.4]])
    )
    m = np.array([[0.1, 0.6, 0.3], [0.4, 0.2, 0.9]])[:, :k]
    for name in fit.estimates:
        target = ic._target(fit, name)
        a = 0 if name.startswith("ey[0") else 2 if "[2" in name else 1
        u, v = (m[0, a] + m[1, a]) / 2, 0.25

        def conditional(b, a=a):
            return sum(g[i, b] * (m[i, a] - m[i, 0]) for i in range(2)) / sum(g[:, b])

        expected = dict(
            ey=u,
            ate=u - v,
            att=conditional(a),
            atc=conditional(0),
            rr=u / v,
            **{"or": u * (1 - v) / (v * (1 - u))},
        )
        assert ic._truth(target, m, ic._weights(target, g)) == pytest.approx(
            expected[name.split("[")[0]]
        )


class _Score(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.asarray(X)[:, 0]
        return np.c_[1 - p, p]


@pytest.fixture(scope="module")
def grid():
    x = np.repeat([0.04, 0.09, 0.1], [50, 12000, 8000])
    a = np.zeros(len(x), int)
    y = np.random.default_rng(412).integers(2, size=len(x))
    for p, k in zip([0.04, 0.09, 0.1], [1, 854, 76], strict=True):
        i = np.flatnonzero(x == p)[: round(p * (x == p).sum())]
        a[i] = 1
        y[i] = 0
        y[i[:k]] = 1
    return _fit(
        pd.DataFrame({"X": x, "A": a, "Y": y}),
        ("ey1",),
        outcome_by_arm=True,
        outcome_learner=DummyClassifier(),
        treatment_learner=_Score(),
        g_bounds=(0.1, 0.9),
        calibrate_propensity=False,
    )


def test_draws(grid):
    g, m = ic._predictions(grid)
    _, worlds, _ = ic._populations(grid.data, ic._target(grid, "ey1"), g, m)
    rng = np.random.default_rng(68)
    for index in (0, 50, 12050):
        source = np.full(20050, index)
        sample = ic._draw(grid.data.subset(source), g[source], worlds[-1].risks[source], rng)
        p = grid.data.covariates[index, 0]
        assert sample.treatment.sum() in range(*_bounds(len(source), p))
        for arm in (0, 1):
            y = sample.outcome[sample.treatment == arm]
            assert y.sum() in range(*_bounds(len(y), worlds[-1].risks[index, arm]))


def _bounds(n, p):
    lo, hi = binom.interval(0.999999, n, p)
    return int(lo), int(hi) + 1


def test_design():
    data = _data()
    data["X"] = np.arange(len(data)) // 2
    for p in (np.full(len(data), 0.5), np.tile([0.3, 0.7], len(data) // 2)):
        fit = _fit(data, design={"treatment_probabilities": p}, g_bounds=(0.005, 0.995))
        sample = ic._draw(fit.data, *ic._predictions(fit), np.random.default_rng(34))
        source = np.random.default_rng(34).integers(len(p), size=len(p))
        assert sample.known_treatment is not None
        np.testing.assert_array_equal(sample.known_treatment.values[:, 1], p[source])
        refit = fit.estimator.refit(sample, random_state=3)
        np.testing.assert_array_equal(refit.nuisance.propensity.values[:, 1], p[source])


def test_copies():
    r = np.random.default_rng(412)
    x = np.repeat(np.arange(20), 10)
    a = r.integers(2, size=x.size)
    fit = _fit(
        pd.DataFrame({"X": x, "A": a, "Y": r.binomial(1, 0.2 + 0.5 * a)}),
        ("ey1",),
        cross_fit=True,
        n_folds=5,
        repeats=2,
        outcome_learner=DecisionTreeClassifier(),
        treatment_learner=DecisionTreeClassifier(),
        random_state=1,
    )
    g, m = (v[:, 1].reshape(-1, 10) for v in ic._predictions(fit))
    assert np.all(np.ptp(g, axis=1) == 0)
    assert np.all(np.ptp(m, axis=1) == 0)
    assert ((g * m).sum(1) / g.sum(1)).mean() == pytest.approx(fit.nuisance.outcome.arms[1].mean())


def test_move(grid):
    g, m = ic._predictions(grid)
    target = ic._target(grid, "ey1")
    m[:50, 1] = 0.25
    groups, worlds, omitted = ic._populations(grid.data, target, g, m)
    assert len(omitted) == 2
    top = worlds[-1]
    assert np.average(top.risks[:12050, 1], weights=g[:12050, 1]) == pytest.approx(
        groups[0].limits[1]
    )
    np.testing.assert_array_equal(top.risks[12050:], m[12050:])
    assert top.truth == pytest.approx(top.risks[:, 1].mean())
    g[:, 1] = 0
    groups, worlds, _ = ic._populations(grid.data, target, g, m)
    assert worlds[-1].risks[:, 1].mean() == pytest.approx(groups[0].limits[1])
    m[:, 1] = 0
    for name in ("rr", "or"):
        ratio = ic.PointTarget(name, "all", 1.0, 0.0)
        assert ic._truth(ratio, m, np.ones(len(m))) is None
        m[:, 1] = 0.5
        empty = grid.data.subset(np.full(len(m), 4))
        _, worlds, omitted = ic._populations(empty, ratio, g, m)
        assert omitted and all(w.truth > 0 for w in worlds)
        m[:, 1] = 0


def test_groups(grid):
    g, m = ic._predictions(grid)
    groups, _, _ = ic._populations(grid.data, ic._target(grid, "ey1"), g, m)
    assert set(groups[0].positions) == set(range(12050))
    data = _data(1200)
    data.loc[:95, "A"] = 0
    p = np.where(np.arange(1200) < 96, 0.01, 0.5)
    fit = _fit(data, design={"treatment_probabilities": p}, g_bounds=(0.005, 0.995))
    groups, worlds, _ = ic._populations(fit.data, ic._target(fit, "ate"), *ic._predictions(fit))
    assert set(groups[0].positions) == set(range(96))
    assert groups[1].people in (1104, 1200)
    assert worlds[0].group_risks[0] == 0 and worlds[-1].group_risks[0] == 1
    assert worlds[0].group_risks[1] > worlds[-1].group_risks[1]
    assert (
        ic._group(fit.data, 1, np.full(1200, 0.5), np.full(1200, 0.5), np.ones(1200)).group.people
        == 1200
    )

    # Expected counts 2.1, 3.1 and 8.1. Doubling skips the middle threshold.
    a = np.r_[np.arange(100) < 2, np.arange(40) < 20, np.arange(100) < 40]
    y = np.r_[np.arange(100) < 1, np.ones(40), np.arange(100) < 10]
    cells = replace(fit.data.subset(np.arange(240)), treatment=a.astype(float), outcome=y)
    p = np.repeat([0.021, 0.025, 0.05], [100, 40, 100])
    assert ic._group(cells, 1, p, np.full(240, 0.5), np.ones(240)).group.people == 140
    # The whole sample has a bigger raw move, but hundreds of expected followers.
    balanced = replace(
        fit.data,
        treatment=np.r_[np.zeros(60), np.tile([0.0, 1.0], 570)],
        outcome=np.tile([0.0, 0.0, 1.0, 1.0], 300),
    )
    p = np.r_[np.full(60, 0.001), np.full(1140, 0.5)]
    assert ic._group(balanced, 1, p, np.full(1200, 0.5), np.ones(1200)).group.people == 60


def _exact(risk):
    # Sum over treated counts and successes. Omitted binomial tails have mass below 1e-15.
    n = 20050
    k = np.arange(1500, 2301)[:, None]
    h = np.arange(300, 2000) / k
    variance = np.maximum(h * (1 - h), 1e-12)
    radius = t.ppf(0.975, k - 1) * np.sqrt(k * (k + 1) / (k - 1) / (0.01 * n * (n - 1) * variance))
    truth = (12050 * risk + 8000 * 931 / 1882) / n
    conditional = (1082 * risk + 800 * 931 / 1882) / 1882
    inside = (h < 0.95) & (abs(logit(h.clip(0.01, 0.99)) - logit(truth)) <= radius)
    low = 300 + inside.argmax(1)[:, None]
    high = 1999 - inside[:, ::-1].argmax(1)[:, None]
    assert np.all(inside.sum(1)[:, None] == high - low + 1)
    return float(
        (
            (binom.cdf(high, k, conditional) - binom.cdf(low - 1, k, conditional))
            * binom.pmf(k, n, 1882 / n)
        ).sum()
    )


def test_exact(grid):
    check = grid.check_interval(n_draws=96, random_state=3127)
    q = 931 / 1882
    upper = ic.beta_quantile(0.975, 856, 227)
    for row, risk in zip(check.rows, (q, (q + upper) / 2, upper), strict=True):
        assert row.truth == pytest.approx((12050 * risk + 8000 * q) / 20050)
        exact = _exact(risk)
        assert abs(row.coverage - exact) < 3.5 * np.sqrt(exact * (1 - exact) / row.shown)


@pytest.mark.parametrize(("name", "p"), [("att", 0.2), ("atc", 0.8)])
def test_mass(name, p):
    data = _data(500)
    data["A"] = np.random.default_rng(7).binomial(1, p, len(data))
    zero = _fit(
        data,
        (name,),
        treatment_learner=DummyClassifier(strategy="most_frequent"),
        calibrate_propensity=False,
    )
    _refused(zero, "chance of 0", invalid=True)
    assert _fit(data, (name,)).check_interval(n_draws=1, random_state=7).rows


def test_counts(monkeypatch):
    fit = _fit(_data(), alpha_sig=0.1)

    def run(pattern):
        sequence = iter(pattern * 5)

        def refit(*args, **kwargs):
            entry = next(sequence)
            if isinstance(entry, Exception):
                raise entry
            return {"ate": SimpleNamespace(supplies_inference=entry is not None, ci=entry)}

        monkeypatch.setattr(TMLE, "refit", refit)
        return fit.check_interval(n_draws=len(pattern), random_state=8)

    hit = (-1, 1)
    miss = (-3, -2)
    check = run([hit, None, DataError("empty arm"), miss, miss, (2, 3)])
    assert check.level == 0.9
    for group in check.groups:
        assert group.limits == pytest.approx(
            binomtest(group.events, group.followers).proportion_ci(0.95)
        )
    assert "90%" in check.summary()
    for row in check.rows:
        assert (
            row.requested,
            row.failed,
            row.withheld,
            row.shown,
            row.covered,
            row.too_low,
            row.too_high,
        ) == (6, 1, 1, 4, 1, 2, 1)
        assert row.coverage == 1 / 4 and row.coverage_all == 1 / 6
        assert row.coverage_range == pytest.approx(tuple(binomtest(1, 4).proportion_ci(0.95)))
    assert run([hit, hit]).rows[0].coverage_range == pytest.approx((0.025**0.5, 1))
    assert run([miss, miss]).rows[0].coverage_range == pytest.approx((0, 1 - 0.025**0.5))
    none = run([None])
    assert np.isnan(none.rows[0].coverage) and "none shown" in none.summary()
    assert np.isnan(none.rows[0].coverage_range).all()
    assert none.rows[0].coverage_all == 0
    with pytest.raises(TypeError):
        run([TypeError()])


def test_cost_warning_points_to_caller(monkeypatch):
    fit = _fit(_data())
    monkeypatch.setattr(ic, "perf_counter", iter([0, 700, 0, 700]).__next__)
    with pytest.warns(CostWarning) as caught:
        method_line = inspect.currentframe().f_lineno + 1
        fit.check_interval(n_draws=1, random_state=8)
        function_line = inspect.currentframe().f_lineno + 1
        ic.check_interval(fit, n_draws=1, random_state=8)
    assert [(w.filename, w.lineno) for w in caught if w.category is CostWarning] == [
        (__file__, method_line),
        (__file__, function_line),
    ]


def test_thin_draws():
    fit = _fit(_data(200))
    g, m = ic._predictions(fit)
    world = ic._populations(fit.data, ic._target(fit, "ate"), g, m)[1][2]
    for count, expected in [(0, "failed"), (1, "withheld"), (2, "shown")]:
        # Fix the source cells by replaying the sample stream. Pick singleton cells.
        rng = np.random.default_rng(np.random.SeedSequence(31).spawn(2)[0])
        cells = rng.integers(200, size=200)
        singles = np.flatnonzero(np.bincount(cells, minlength=200) == 1)
        g[:, 1] = 0
        g[singles[:count], 1] = 1
        g[:, 0] = 1 - g[:, 1]
        status = ic._one(fit.estimator, fit.data, "ate", g, world, 31)
        if expected == "shown":
            assert status in ("covered", "too_low", "too_high")
        else:
            assert status == expected


def test_unchanged():
    fit = _fit(_data())
    blob = dumps(fit)
    state = np.random.get_state()  # noqa: NPY002 - observe the global generator

    def facts():
        e = fit["ate"]
        return e.psi, e.std_error, e.ci, e.inference, e.support, fit.estimator.random_state

    before = facts()
    serial = fit.check_interval(n_draws=2, random_state=5)
    with parallel_config(backend="threading"):
        parallel = fit.check_interval(n_draws=2, n_jobs=2, random_state=5)
    assert serial == parallel
    assert facts() == before
    assert dumps(fit) == blob
    np.testing.assert_equal(state, np.random.get_state())  # noqa: NPY002
    assert loads(blob).check_interval(n_draws=2, random_state=5) == serial


def _refused(fit, fragment, *, invalid=False, name=None):
    refusal = ic.interval_check_refusal(fit, name)
    assert refusal.reason.value == ("invalid_declaration" if invalid else "implementation_gap")
    assert refusal.roadmap == (None if invalid else "X82")
    assert fragment in refusal.condition and "CoverageStudy" in refusal.alternative
    with pytest.raises(CapabilityError) as caught:
        fit.check_interval(name, n_draws=1)
    assert str(caught.value) == refusal.message()


def test_refusals(monkeypatch):
    data = _data()
    data["S"] = (data.X > 0).astype(int)
    data["C"] = np.arange(len(data)) // 3
    data["W"] = 1.0
    data["D"] = (np.arange(len(data)) % 7 != 0).astype(int)
    fit = _fit(data)
    cross = _fit(data, cross_fit=True, n_folds=5)
    frozen = cross.estimator.refit(cross.data, frozen_folds=(cross.nuisance.folds,))
    thin = _fit(data.assign(A=(np.arange(len(data)) == 0).astype(int)))
    multi = _fit(data.assign(A=np.arange(len(data)) % 3))
    nu = multi.nuisance
    prop = replace(nu.propensity, values=nu.propensity.values * 0.8)
    broken = replace(
        multi, _repeats=(replace(multi._repeats[0], nuisance=replace(nu, propensity=prop)),)
    )
    settings = {
        "cross_fit": False,
        "estimands": ("ate",),
        "random_state": 6,
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
    }
    collab = CTMLE(**settings).fit(data, **ROLES).single()
    iptw = AdaptiveIPTW(**settings).fit(data, **ROLES).single()
    ratios = _fit(data, ("rr", "or"), outcome_learner=DummyClassifier(strategy="most_frequent"))

    def stop(*args, **kwargs):
        pytest.fail("refit attempted")

    monkeypatch.setattr(TMLE, "refit", stop)
    _refused(_fit(data.assign(Y=data.X**2), outcome_learner=LinearRegression()), "score")
    _refused(_fit(data, design={"strata": ["S"], "covariates": ["X", "S"]}), "stratum")
    _refused(_fit(data, design={"id": "C"}), "cluster")
    _refused(_fit(data, design={"weights": "W"}), "weights")
    _refused(_fit(data, design={"delta": "D"}, missingness_learner=LogisticRegression()), "missing")
    _refused(_fit(data, ("ey_obs",)), "observed mean")
    _refused(broken, "add to one", name=next(iter(broken)))
    _refused(collab, "chosen")
    _refused(iptw, "outcome model")
    for name in ("rr", "or"):
        _refused(ratios, "risk of 0", invalid=True, name=name)
    _refused(thin, "interval", invalid=True)
    _refused(frozen, "folds", invalid=True)
    _refused(replace(fit, estimator=None), "settings", invalid=True)
    _refused(multi, ic.interval_check_call(multi, next(iter(multi))), invalid=True)
    assert ic.interval_check_call(fit, "ate") == "result.check_interval()"
    for cls in _saved_result_classes():
        assert callable(cls.check_interval)


@pytest.mark.parametrize("kind", KINDS)
def test_sweep(kind):
    result = KINDS[kind].build()
    name = next(iter(getattr(result, "estimates", {})), None)
    refusal = ic.interval_check_refusal(result, name)
    if isinstance(result, _saved_result_classes()):
        restored = loads(dumps(result))
        assert callable(restored.check_interval)
        assert ic.interval_check_refusal(restored, name) == refusal
    if refusal is None:
        assert ic.check_interval(result, name, n_draws=1, random_state=11).rows
    else:
        with pytest.raises(CapabilityError) as caught:
            ic.check_interval(result, name, n_draws=1)
        assert str(caught.value) == refusal.message()


@pytest.mark.parametrize("options", [{"cv_evaluation": True}, {"repeats": 3}])
def test_first_split(options, monkeypatch):
    fit = _fit(_data(), cross_fit=True, n_folds=5, **options)
    first = fit.nuisances[0]
    g, m = ic._predictions(fit)
    np.testing.assert_array_equal(g, first.propensity.values)
    np.testing.assert_array_equal(m[:, 1], first.outcome.arms[1])
    refit = TMLE.refit
    assignments = []

    def observe(self, *args, **kwargs):
        result = refit(self, *args, **kwargs)
        assert result.estimator.cv_evaluation == options.get("cv_evaluation", False)
        assert len(result.nuisances) == options.get("repeats", 1)
        folds = tuple(n.folds for n in result.nuisances)
        for new, original in zip(folds, fit.nuisances, strict=True):
            assert new.n_folds == 5
            assert new != original.folds
        assignments.append(folds)
        return result

    monkeypatch.setattr(TMLE, "refit", observe)
    check = fit.check_interval(n_draws=2, random_state=9)
    assert len(assignments) == 2 * len(check.rows)
    assert len({f[0].assignment.tobytes() for f in assignments}) == 2
    fitted = next(r for r in check.rows if r.population == "as fitted")
    assert fitted.truth == pytest.approx(np.mean(first.outcome.arms[1] - first.outcome.arms[0]))
    assert fitted.shown == 2


def test_print():
    check = _fit(_data()).check_interval(n_draws=2, random_state=3)
    for text in (check.summary(), check._repr_html_(), repr(check), str(check.to_frame())):
        assert all(word not in text.lower() for word in ("pass", "valid", "supported"))
    assert check.to_frame()["truth"].tolist() == [r.truth for r in check.rows]


def _loop_group(p, risk, weights, took, y):
    """Score every candidate set one at a time, in the words of the rule."""
    best = (-1.0, None)
    for cut in np.unique(p):
        inside = p <= cut
        followers = inside & took
        if followers.any():
            interval = binomtest(int(y[followers].sum()), int(followers.sum())).proportion_ci(0.95)
            low, high = interval.low, interval.high
        else:
            low, high = 0.0, 1.0
        now = np.average(risk[inside], weights=p[inside])
        up = max(0.0, (high - now) / (1 - now)) * (weights * (1 - risk))[inside].sum()
        down = max(0.0, (now - low) / now) * (weights * risk)[inside].sum()
        events = (p * risk)[inside].sum()
        rarer = min(events, p[inside].sum() - events)
        score = max(up, down) / np.sqrt(1 + rarer)
        if score > best[0] + 1e-12:
            best = (score, inside)
    return set(np.flatnonzero(best[1]))


@pytest.mark.parametrize("seed", range(8))
def test_group_score_against_a_loop(seed):
    # Laws with common and rare events, so either side of the move and either outcome decides.
    r = np.random.default_rng(seed)
    n = 240
    x = r.integers(0, 12, n)
    p = np.linspace(0.02, 0.6, 12)[x]
    risk = (np.linspace(0.05, 0.4, 12) if seed % 2 else np.linspace(0.95, 0.6, 12))[x]
    data = _fit(_data(n)).data
    data = replace(
        data, treatment=r.binomial(1, p).astype(float), outcome=r.binomial(1, risk) * 1.0
    )
    g = np.column_stack((1 - p, p))
    m = np.column_stack((risk[::-1], risk))
    for population in ("all", "value", "reference"):
        target = ic.PointTarget("difference", population, 1.0, 0.0)
        weights = {"all": np.ones(n), "value": p, "reference": 1 - p}[population]
        groups, _, _ = ic._populations(data, target, g, m)
        for arm, group in zip((1, 0), groups, strict=True):
            expected = _loop_group(
                g[:, arm], m[:, arm], weights, data.treatment == arm, data.outcome
            )
            assert set(group.positions) == expected


def test_equal_scores_keep_the_smaller_set():
    data = _fit(_data(200)).data
    p = np.repeat([0.1, 0.5], 100)
    # Nobody in the second cell carries weight or can be told from the first: equal scores.
    data = replace(data, treatment=np.zeros(200), outcome=np.zeros(200))
    group = ic._group(data, 1, p, np.zeros(200), np.repeat([1.0, 0.0], 100)).group
    assert group.people == 100


def test_declared_chances_split_a_covariate_cell():
    data = _data()
    data["X"] = np.arange(len(data)) // 10
    p = np.tile([0.3, 0.7], len(data) // 2)
    fit = _fit(
        data,
        design={"treatment_probabilities": p},
        cross_fit=True,
        n_folds=5,
        outcome_learner=DecisionTreeClassifier(min_samples_leaf=5),
    )
    raw = pd.DataFrame({"x": data.X, "p": p, "m": fit.nuisance.outcome.arms[1]})
    expected = raw.groupby(["x", "p"]).m.transform("mean")
    assert not np.allclose(expected, raw.groupby("x").m.transform("mean"))
    np.testing.assert_allclose(ic._predictions(fit)[1][:, 1], expected)


def test_refits_build_no_bootstrap_or_band(monkeypatch):
    fit = _fit(_data(), n_bootstrap=20, simultaneous=True)
    seen = []

    def refit(self, *args, **kwargs):
        seen.append((self.n_bootstrap, self.simultaneous))
        return {"ate": SimpleNamespace(supplies_inference=True, ci=(-1, 1))}

    monkeypatch.setattr(TMLE, "refit", refit)
    fit.check_interval(n_draws=1, random_state=8)
    assert set(seen) == {(0, False)}
    assert fit.estimator.n_bootstrap == 20


def test_frame_keeps_the_backend_of_the_fit():
    check = _fit(pl.DataFrame(_data())).check_interval(n_draws=1, random_state=3)
    frame = check.to_frame()
    assert isinstance(frame, pl.DataFrame)
    assert frame["population"].to_list() == [row.population for row in check.rows]
