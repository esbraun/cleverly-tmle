"""Constant final levels in a varying binary endpoint."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators.serialize import dumps, loads
from cleverly.estimators.tmle import TMLE
from cleverly.interventions import Rule, Static
from cleverly.longitudinal import LTMLE, DynamicRegimen


def data(g, n=1000, q=0.02, p=0.005, o=0.4):
    w = g.uniform(size=n)
    a = g.binomial(1, 0.4, n)
    y = g.binomial(1, np.where((a == 1) & (w > 1 - q), p, o))
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def fit(f, q=0.02, k=1, learner=None, **kw):
    rule = DynamicRegimen("rule", (lambda h: (h["W"] > 1 - q).astype(float),), rule_kind="known")
    return LTMLE(
        {"never": 0, "rule": rule},
        reference="never",
        outcome_learner=LinearRegression() if learner is None else learner,
        treatment_learner=LogisticRegression(),
        n_folds=k,
        random_state=387170011,
    ).fit(f, outcome="Y", treatment=["A"], baseline=["W"], time_varying=[[]], **kw)


def point(f):
    return TMLE(
        interventions=[
            Rule(lambda d: (d["W"] > 0.98).astype(int), name="rule", rule_kind="known"),
            Static(0),
        ],
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        cross_fit=False,
        random_state=387170011,
    ).fit(f, outcome="Y", treatment="A", covariates=["W"])


def two(g, censor=False):
    n = 1000
    w = g.uniform(size=n)
    a = g.binomial(1, 0.5, n)
    l = g.binomial(1, 0.5, n)
    b = g.binomial(1, np.where(w > 0.85, 0.03, 0.4))
    y = g.binomial(1, np.where((w > 0.85) & (b == 1), 0.5, 0.4))
    f = pd.DataFrame({"W": w, "A": a, "L": l, "B": b, "Y": y})
    kw = {}
    if censor:
        f["C1"] = g.binomial(1, 0.7, n)
        f["C2"] = 1.0
        f.loc[f.C1 == 0, ["L", "B", "Y", "C2"]] = np.nan
        kw = {"censoring_learner": LogisticRegression()}
    z = f.Y[(f.W > 0.85) & (f.A == 1) & (f.B == 1)]
    if not len(z) or z.min() != z.max():
        return
    plan = DynamicRegimen("rule", (1, lambda h: (h["W"] > 0.85).astype(float)), rule_kind="known")
    result = LTMLE(
        {"rule": plan},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=1,
        random_state=387170011,
        **kw,
    ).fit(
        f,
        outcome="Y",
        treatment=["A", "B"],
        baseline=["W"],
        censoring=["C1", "C2"] if censor else None,
        time_varying=[[], ["L"]],
    )
    steps = {s.time: s for s in next(iter(result.fits.values())).steps}
    prefix = np.where(steps[2].at_risk, steps[1].clever, 0.0)
    assert np.all(prefix[f.B.isna()] == 0)
    return next(iter(result.estimates.values())), prefix


KEY = "ey_regimen[rule]"


def example():
    return data(np.random.default_rng([387170011, 1, 1, 1, 1]))


def allowance(e):
    assert e.supplies_inference
    return (e.std_error - np.sqrt(e.variance)) * norm.isf(e.alpha / 2)


@pytest.mark.parametrize("case", ["raw", "flip", "reverse", "zero", "rescale", "heavy"])
def test_seven(case):
    f = example()
    if case == "flip":
        f.Y = 1 - f.Y
    if case == "reverse":
        f = f.iloc[::-1].reset_index(drop=True)
    kw = {}
    if case in ("zero", "rescale", "heavy"):
        f["H"] = 100.0 if case == "rescale" else 1.0
        if case == "zero":
            f.loc[len(f)] = [0.999, 1, 1, 0]
        if case == "heavy":
            f.loc[f.index[(f.W > 0.98) & (f.A == 1)][0], "H"] = 40
        kw["weights"] = "H"
    r = fit(f, **kw)
    e = loads(dumps(r)).estimates[KEY]
    heavy = case == "heavy"
    assert allowance(e) == pytest.approx(0.07505764 if heavy else 0.00942118, abs=1e-6)
    want = (0.260433, 0.540031) if heavy else (0.368968, 0.466183)
    if case == "flip":
        want = (0.533817, 0.631032)
    assert e.ci == pytest.approx(want, abs=1e-6)
    if case == "raw":
        assert e.std_error == pytest.approx(0.02487648, abs=1e-7)
        assert e.support.label == "experimental"
        assert e._before_level.variance == e.variance
        for changed in (
            {"psi": 0.3},
            {"_record": None},
            {"alpha": 0.1},
            {"variance": 0.1},
            {"_level_hits": ()},
            {"influence_curve": -e.influence_curve},
        ):
            assert not replace(e, **changed).supplies_inference


def test_point():
    e = point(example()).single().estimates["ey_regime[rule]"]
    assert allowance(e) > 0
    assert e.support.label == "supported"


@pytest.mark.parametrize(("n", "k", "o"), [(800, 1, 0.02), (1000, 5, 0.4), (10000, 1, 0.2)])
def test_counts(n, k, o):
    q = 0.02 if n < 2000 else 0.5
    f = data(np.random.default_rng([38762011, n, k, int(100 * o), 3]), n, q, 0, o)
    if n == 800:
        f.loc[f.W > 0.98, "A"] = 0
        f.loc[0, ["W", "A", "Y"]] = [0.999, 1, 0]
    if k == 5:
        f["H"] = 1.0
        f.loc[f.index[(f.W > 0.98) & (f.A == 1)][0], "H"] = 27.0
    for flip in (False, True):
        t = f.copy()
        if flip:
            t.Y = 1 - t.Y
        e = fit(t, q, k, **({"weights": "H"} if k == 5 else {})).estimates[KEY]
        if n == 800:
            assert e.supplies_inference
            assert e.ci == pytest.approx(
                (0.929081, 0.994143) if flip else (0.005857, 0.070919), abs=1e-6
            )
        else:
            assert allowance(e) == pytest.approx(0.065007 if k == 5 else 0.00092673, abs=1e-6)


def test_retention():
    g = np.random.default_rng([38762011, 2, 9, 1, 3])
    while not (got := two(g, True)):
        pass
    e, prefix = got
    assert e.supplies_inference
    assert e.ci[1] == pytest.approx(0.522811, abs=1e-6)
    r = e._record
    assert np.mean(prefix * r._policy(1)[:, 1]) == pytest.approx(0.132638, abs=1e-6)


@pytest.mark.parametrize(
    ("x", "alpha", "mass", "worst", "d"),
    [
        ([0.03, 0.04], 0.05, 0.08, 0.05904555, 0.06735089),
        ([0.03, 0.04], 0.001, 0.07, 0.06845081, 0.06845081),
        ([0.19, 0.0001], 0.05, 0.01, 0.18525, 0.18525),
        ([0.1, 0.1], 0.05, 0.1, 0.2 * (1 - np.sqrt(0.025)), 0.2 * (1 - np.sqrt(0.025))),
    ],
)
def test_budget(x, alpha, mass, worst, d):
    from cleverly.inference._hidden import _level_shift

    for order in (x, x[::-1]):
        assert _level_shift(np.array(order), mass, alpha) == pytest.approx((worst, d), abs=1e-7)


@pytest.mark.parametrize("error", [0.1, -0.1])
@pytest.mark.parametrize("visits", [1, 2])
def test_drift(error, visits):
    from itertools import product

    # Only the last Q is wrong. Sum the fitted expansion over the observed law.
    drift = 0.0
    for history in product((0, 1), repeat=visits):
        probability = np.prod([0.4 if bit else 0.6 for bit in history])
        for y in (0, 1):
            earlier = float(all(history[:-1])) / 0.5 ** (visits - 1)
            final = float(all(history)) / 0.5**visits
            drift += probability * 0.5 * (earlier * error + final * (y - 0.5 - error))
    assert drift == pytest.approx(np.sign(error) * 0.02 * 0.8 ** (visits - 1))


def test_off_score_and_vetoes():
    from cleverly.inference._hidden import _mean_shift

    e = fit(example())[KEY]
    r = e._record
    y = r.population.outcome.copy()
    y[r.final_score == 0] = 1 - y[r.final_score == 0]
    changed = replace(r, population=replace(r.population, outcome=y))
    assert _mean_shift(changed, b"", e.n, e.alpha) == pytest.approx(allowance(e))
    for status in ("separated_score_plugin", "truncated_cumulative_plugin"):
        before = replace(e._before_level, inference=status)
        held = replace(e._as_input(), _before_level=before)
        assert not held._restore_mean().supplies_inference
    for values in (np.zeros(e.n), example().Y * 100.0):
        assert not fit(example().assign(Y=values))[KEY].supplies_inference
    f = example()
    f.loc[f.W > 0.98, "A"] = 0
    assert fit(f)[KEY]._level_source is None


def test_report():
    from cleverly.inference.multiplier import band_member
    from cleverly.longitudinal.estimator import _refit_bound
    from cleverly.plotting._core import estimate_interval

    r = loads(dumps(fit(example())))
    e = r[KEY]
    assert not band_member(e)
    assert r.covariance([KEY])[0, 0] == pytest.approx(e.variance)
    row = r.to_frame().iloc[list(r.estimates).index(KEY)]
    assert (row.std_err, row.ci_lower, row.ci_upper) == (e.std_error, *e.ci)
    assert KEY in str(r.summary())
    assert (estimate_interval(e).lower, estimate_interval(e).upper) == e.ci
    for limit in e.ci:
        assert e.wald_test(null=limit).pvalue == pytest.approx(e.alpha)
    again = _refit_bound(r, r._repeats[0], (0.05, 1.0)).estimates[KEY]
    assert again.ci == e.ci
    names = [KEY, "ey_regimen[never]"]
    pair = r["ate_regimen[rule vs never]"]
    assert not pair.components[0].supplies_inference
    for order, ci in [(names, pair.ci), (names[::-1], tuple(-v for v in pair.ci[::-1]))]:
        assert r.contrast(lambda p: p[0] - p[1], order).ci == pytest.approx(ci)
    assert not r.contrast(lambda p: 2 * p[0], [KEY]).supplies_inference


@pytest.mark.parametrize("mode", ["repeats", "jackknife", "replicates", "estimated", "limits"])
def test_exclusions(mode, monkeypatch):
    from cleverly import ReplicateDesign
    from cleverly.longitudinal import LongitudinalData

    f = example().assign(H=1.0, G=np.arange(1000) % 50)
    options = {}
    fields = {}
    if mode == "replicates":
        columns = tuple(f"jk{i}" for i in range(10))
        for j, column in enumerate(columns):
            f[column] = (f.index % 10 != j) * 10 / 9
        fields.update(weights="H", replicates=ReplicateDesign(columns=columns, type="JK1"))
    if mode == "jackknife":
        fields["id"] = "G"
        options["cluster_variance"] = "jackknife"
    if mode == "estimated":
        fields.update(weights="H", weights_estimated=True)
    if mode == "limits":
        options["g_bounds"] = (0.49, 0.51)
        # A binding bound alone need not veto inference. Exercise the actual veto branch.
        monkeypatch.setattr("cleverly.longitudinal.estimator.bound_hides", lambda *args: True)
    if mode == "repeats":
        options["repeats"] = 2
    rule = DynamicRegimen("rule", (lambda h: (h["W"] > 0.98).astype(float),), rule_kind="known")
    d = LongitudinalData.from_frame(f, outcome="Y", treatment=["A"], baseline=["W"], **fields)
    e = LTMLE(
        {"rule": rule},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        random_state=387170011,
        n_folds=5 if mode == "repeats" else 1,
        **options,
    ).fit(d)[KEY]
    assert not e.supplies_inference
    assert e._level_source is None


def test_retarget_from_repeats():
    est = TMLE(
        interventions=[
            Rule(lambda d: (d["W"] > 0.98).astype(int), name="rule", rule_kind="known"),
            Static(0),
        ],
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        repeats=2,
        simultaneous=False,
        random_state=918267,
    )
    result = est.fit(example(), outcome="Y", treatment="A", covariates=["W"]).single()
    key = "ey_regime[rule]"
    assert not result[key].supplies_inference
    for draw in result._repeats:
        replay, _ = est.retarget(result.data, draw.nuisance, estimands=["ey_regime"])
        assert replay[key].inference == result[key].inference == "constant_arm_cell_plugin"


def test_invalid_saved_mean():
    r = fit(example())
    e = r[KEY]
    object.__setattr__(e, "_added", 99.0)
    object.__setattr__(r._repeats[0].estimates[KEY], "_added", 99.0)
    assert loads(dumps(r))._repeats[0].estimates[KEY]._added < 1
    assert loads(dumps(r))[KEY].ci == pytest.approx((0.368968, 0.466183), abs=1e-6)
    object.__setattr__(e, "_record", None)
    assert loads(dumps(r))[KEY].inference == "constant_node_plugin"


@pytest.mark.parametrize("loaded", [False, True])
@pytest.mark.parametrize("fault", ["removed", "unscaled", "different", "variance"])
def test_restored_correction(fault, loaded):
    result = point(example()).single()
    if loaded:
        result = loads(dumps(result))
    e = result["ey_regime[rule]"]
    raw = e._before_level.variance
    assert e.leverage.scales_variance and e.variance > raw
    assert result.covariance([e.name])[0, 0] == pytest.approx(e.variance)
    if fault == "removed":
        changes = {"leverage": None, "variance": raw}
    elif fault == "unscaled":
        changes = {"leverage": replace(e.leverage, scales_variance=False)}
    elif fault == "different":
        other = replace(e.leverage, label_count=e.leverage.label_count + 1)
        changes = {"leverage": other, "variance": raw * other.multiplier}
    else:
        changes = {"variance": raw}
    invalid = replace(e, **changes)
    assert invalid.inference == "constant_arm_cell_plugin"
    assert not invalid.supplies_inference
    # Bypass construction to exercise the loader's own validation.
    for name, value in changes.items():
        object.__setattr__(e, name, value)
    assert not loads(dumps(result))[e.name].supplies_inference


def test_unscaled_saved_correction():
    result = point(example()).single()
    e = result["ey_regime[rule]"]
    object.__setattr__(e.leverage, "scales_variance", False)
    assert not loads(dumps(result))[e.name].supplies_inference


def test_uncorrected_rule_mean():
    from cleverly.inference.influence import apply_leverage, without_leverage

    result = loads(dumps(point(example()).single()))
    e = result["ey_regime[rule]"]
    draw = result._repeats[0]
    replay, _ = result.estimator.retarget(result.data, draw.nuisance, estimands=["ey_regime"])
    raw, record = without_leverage(e)
    # A direct retarget applies the correction once, as the fit does.
    assert replay[e.name].leverage.multiplier == record.multiplier
    assert replay[e.name].ci == pytest.approx(e.ci)
    for uncorrected in (draw.estimates[e.name], raw):
        assert uncorrected.leverage is None
        assert uncorrected.variance == e._before_level.variance
        assert uncorrected.supplies_inference and uncorrected._added > 0
        assert not replace(uncorrected, leverage=record, variance=e.variance).supplies_inference
    assert apply_leverage(raw, record).ci == e.ci


def test_private_mean_leverage():
    e = point(example()).single()["ey_regime[rule]"]
    assert e.leverage is not None
    private = replace(e._before_level, leverage=e.leverage)
    held = replace(e._as_input(), _before_level=private)
    assert private.supplies_inference
    assert not held._restore_mean().supplies_inference


def test_diagnostics_keep_original_spread():
    from cleverly.inference.influence import _refutation_input
    from cleverly.sensitivity.missingness import _plugin_spread

    e = point(example()).single()["ey_regime[rule]"]
    held = _refutation_input(e)
    assert held.inference == "constant_arm_cell_plugin"
    assert held.plugin_std_error == np.sqrt(e._level_source.variance) < np.sqrt(e.variance)
    assert np.sqrt(e.variance) < e.std_error
    for mar in (False, True):
        payload = _plugin_spread(e, e.psi, e.psi, mar=mar)
        assert payload["plugin_std_err"] == held.plugin_std_error


@pytest.mark.parametrize("case", ["small", "heavy"])
def test_point_keeps_arm_correction(case, monkeypatch):
    """The allowance adds to the interval the same fit reports without the level check."""
    n, q, o, a = (60, 0.3, 0.3, 0.4) if case == "small" else (400, 0.02, 0.4, 0.4)
    g = np.random.default_rng(387)
    while True:
        w, t = g.uniform(size=n), g.binomial(1, a, n)
        rule = (w > 1 - q).astype(int)
        y = np.where((t == 1) & (rule == 1), 0, g.binomial(1, o, n))
        if ((t == 1) & (rule == 1)).sum() >= 3:
            break
    f = pd.DataFrame({"W": w, "A": t, "Y": y, "H": 1.0})
    if case == "heavy":
        f.loc[f.index[(f.W < 0.5) & (f.A == 0)][0], "H"] = 40.0

    def run():
        return (
            TMLE(
                interventions=[
                    Rule(lambda d: (d["W"] > 1 - q).astype(int), name="rule", rule_kind="known"),
                    Static(0),
                ],
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                random_state=1,
            )
            .fit(f, outcome="Y", treatment="A", covariates=["W"], weights="H")
            .single()
        )

    result = run()
    e = result["ey_regime[rule]"]
    monkeypatch.setattr(TMLE, "_check_levels", False)
    ordinary = run()["ey_regime[rule]"]
    assert e._added > 0 and e.leverage is not None and ordinary.leverage is not None
    assert e.leverage.multiplier == ordinary.leverage.multiplier > 1.03
    assert e.variance == ordinary.variance
    assert e.inference == ordinary.inference == "sparse_arm_plugin"
    assert e.support.label == ordinary.support.label == "experimental"
    held = e._as_input()
    assert held.leverage is None
    assert held.support == e._level_source.support
    assert held.support != e.support
    # The ordinary error is already corrected, so the whole gap is the allowance.
    share = f.H[1 - q < f.W].sum() / f.H.sum()
    count = ((1 - q < f.W) & (f.A == 1)).sum()
    gap = norm.isf(0.025) * (e.std_error - ordinary.std_error)
    assert gap >= share * (1 - 0.025 ** (1 / count)) * (1 - 1e-12)
    assert e.ci[0] < ordinary.ci[0] < ordinary.ci[1] < e.ci[1]
    assert loads(dumps(result))[e.name].ci == e.ci


def test_marginal_only():
    from cleverly.inference.influence import interval_reference
    from cleverly.inference.results import reported_status
    from cleverly.sensitivity.omitted_variable import omitted_variable_bounds

    r = point(example()).single()
    e = r["ey_regime[rule]"]
    assert e._added > 0
    assert reported_status(r.estimates) == reported_status(
        {k: v._as_input() for k, v in r.estimates.items()}
    )
    assert r.covariance([e.name])[0, 0] == pytest.approx(e.variance)
    ninety = interval_reference(e, level=0.9)
    assert ninety.std_error == e.std_error
    assert e.ci[0] < ninety.lower < e.psi < ninety.upper < e.ci[1]
    assert omitted_variable_bounds(r, e.name).inference == "constant_arm_cell_plugin"
