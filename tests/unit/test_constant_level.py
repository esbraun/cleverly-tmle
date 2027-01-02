"""Treatment levels with a single outcome among scored followers."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.interventions import Incremental
from cleverly.learners._sklearn_logistic import logistic_regression
from cleverly.longitudinal import IPSI, LTMLE, SDR, DynamicRegimen
from cleverly.msm import MSM


def panel(value=5.0, binary=False):
    rng = np.random.default_rng(38500)
    a, v, w = rng.integers(2, size=(3, 600))
    y = rng.binomial(1, 0.5, 600) if binary else rng.uniform(0, 10, 600)
    return pd.DataFrame({"A": a, "V": v, "W": w, "Y": np.where((a == 1) & (w == 1), value, y)})


def fit(d, engine=LTMLE, *, binary=False, off=False, folds=1, **kwargs):
    plans = {
        "r": DynamicRegimen("r", (lambda h: np.asarray(h["W"]),), rule_kind="known"),
        "never": 0,
    }
    if engine is IPSI:
        plans = {"r": Incremental(2.0), "never": Incremental(1.0)}
    est = engine(
        plans,
        n_folds=folds,
        random_state=0,
        outcome_learner=LogisticRegression() if binary else LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=None if binary else (-1.0, 12.0),
        **kwargs,
    )
    est._check_levels = not off
    return est.fit(d, treatment=["A"], baseline=["W", "V"], outcome="Y")


def held(result):
    return {n for n, e in result.estimates.items() if e.inference == "constant_node_plugin"}


@pytest.mark.parametrize("value,binary", [(0.0, False), (5.0, False), (0, True), (1, True)])
def test_rule(value, binary):
    d = panel(value, binary)
    before = fit(d, binary=binary, off=True, reference="never")
    after = fit(d, binary=binary, reference="never")
    assert not held(before)
    if binary:
        assert not held(after)
        mean = after["ey_regimen[r]"]
        assert mean._level_loss == "constant_node_plugin" and mean._added > 0
        assert mean.supplies_inference and mean.std_error > before[mean.name].std_error
    else:
        assert held(after) == {n for n in before.estimates if "[r" in n}
    for n, e in after.estimates.items():
        old = before.estimates[n]
        # A shown contrast can also add variance for outcomes its followers may have missed.
        assert (
            np.array([e.psi, e.variance]).tobytes() == np.array([old.psi, old.variance]).tobytes()
        )
        if e._restored:
            assert e.std_error >= old.std_error
        elif n not in held(after):
            assert e.ci == old.ci


@pytest.mark.parametrize("engine", [LTMLE, SDR, IPSI])
def test_routes(engine):
    d = panel()
    if engine is IPSI:
        d.loc[d.A == 1, "Y"] = 5.0
    result = fit(d, engine, folds=5)
    assert held(result) == {"ey_regimen[r]", "ate_regimen[never vs r]"}
    d.loc[d.index[(d.A == 1) & (d.W == 1)][0], "Y"] = 4.0
    assert not held(fit(d, engine, folds=5))


def test_scored():
    from cleverly.longitudinal.sequential import constant_levels, scored_rows

    d = panel(0.3)
    result = fit(d)
    f = next(f for f in result.repeats[0].fits.values() if f.regimen.label == "r")
    data = result.data
    rows = scored_rows(data, f)
    np.testing.assert_array_equal(rows, d.A == d.W)
    i, j = np.flatnonzero(rows & (d.A == 1))[:2]
    d.loc[i, "Y"] = 0.1 + 0.2
    assert "ey_regimen[r]" in held(fit(d))
    step = f.steps[0]
    for key, value in (("clever", 0.0), ("trained_on", False)):
        field = getattr(step, key).copy()
        field[i] = value
        changed = replace(f, steps=(replace(step, **{key: field}),))
        assert not scored_rows(data, changed)[i]
    keep = rows.copy()
    keep[(d.A == 1) & (d.index != j)] = False
    assert constant_levels(data, f, support=keep) == ((1, 1, 0.3, 1),)
    keep[j] = False
    assert not constant_levels(data, f, support=keep)
    d.loc[i, "Y"] = 0.301
    assert not held(fit(d))
    d.loc[(d.A == 0) & (d.W == 0), "Y"] = 2.0
    d.loc[i, "Y"] = 0.3
    result = fit(d)
    f = next(f for f in result.repeats[0].fits.values() if f.regimen.label == "r")
    assert len(constant_levels(result.data, f)) == 2


@pytest.mark.parametrize("engine", [LTMLE, SDR, IPSI])
@pytest.mark.parametrize("indicator", [False, True])
def test_projection(engine, indicator):
    d = panel()
    exposed = (d.A == 1) & ((d.W == 1) | (engine is IPSI))
    d.loc[exposed & (d.V == 0), "Y"] = d.index[exposed & (d.V == 0)] % 7
    d.loc[exposed & (d.V == 1), "Y"] = 5.0

    def design(label, time, h):
        v = np.asarray(h["V"])
        return np.c_[
            (1 - v if indicator else np.ones_like(v)) * (label == "r"),
            v * (label == "r"),
            np.full(len(v), label != "r"),
        ]

    model = MSM(design=design, terms=("low", "high", "other"), design_kind="known", link="identity")
    before = fit(d, engine, off=True, msm=model)
    result = fit(d, engine, msm=model)
    assert all(e.supplies_inference for e in before.estimates.values())
    assert held(result) == {"msm_regimen[high]"}
    d.loc[d.index[exposed & (d.V == 1)][0], "Y"] = 4.0
    after = fit(d, engine, msm=model)
    assert all(e.supplies_inference for e in after.estimates.values())


def warning_fit(case):
    d = panel()
    if case == "part":
        vary = (d.V == 0) & (d.W == 1) & (d.A == 1)
        d.loc[vary, "Y"] = d.index[vary] % 7
    elif case == "pooled":
        # The treated followers are all in V=1. Their spread is below rounding
        # precision on the pooled scale, but visible on the smaller V=1 scale.
        d.loc[d.V == 0, "W"] = 0
        d.loc[d.V == 1, "Y"] *= 0.001
        treated = (d.V == 1) & (d.A == 1) & (d.W == 1)
        d.loc[treated, "Y"] = (d.index[treated] % 2) * 1e-15

    def design(label, time, h):
        return np.c_[
            np.full(len(h), label == "r"),
            np.asarray(h["V"]) * (label == "r"),
            np.full(len(h), label != "r"),
        ]

    model = MSM(design=design, terms=("base", "difference", "other"), design_kind="known")
    return fit(d, msm=model)


@pytest.mark.parametrize("case", ["pooled", "part", "both"])
def test_projection_warning(case):
    with pytest.warns(Warning) as caught:
        result = warning_fit(case)
    names = {"msm_regimen[difference]"}
    if case == "both":
        names.add("msm_regimen[base]")
    assert held(result) == names
    message = " ".join(str(w.message) for w in caught)
    assert message.count("r at horizon 1, visit 1, level 1,") == len(names)
    source = "one separate part of the model" if case == "part" else "pooled"
    assert f"difference ({source})" in message


def parts(x, slope=1.0, weights=None, mass=None):
    from cleverly._model_scope import _row_support

    n = len(x)
    return _row_support(
        np.asarray(x, float)[:, None, :],
        np.ones(n) if weights is None else weights,
        np.ones((n, 1)) if mass is None else mass[:, None],
        np.broadcast_to(slope, (n,))[:, None],
    )


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("scale", [1, 1e6])
@pytest.mark.parametrize("factor", [0.99, 1.01])
def test_bridge(extra, scale, factor):
    delta = 0.0
    for _ in range(4):
        x = np.array([[1.0, 0], [0, scale], [0.5, 0.5 * delta * scale]])
        if extra:
            x = np.pad(x, ((0, 2), (0, 2)))
            x[-2:, -2:] = [[1, 1], [1, 1.00001]]
        delta = factor * max(1e-6, 100 * np.finfo(float).eps * np.linalg.cond(x / abs(x).max(0)))
    g, _, bad = parts(x)
    assert not bad.any()
    assert (g[0, 0] == g[1, 0]) == (factor > 1)


def test_small_loading():
    # Within the solve block the bridge's second loading is just above 1e-9.
    g, read, bad = parts([[1, 0], [0, 1], [0.5, 1.3e-9]])
    assert not bad.any()
    assert g[0, 0] != g[1, 0]
    assert read[2, 0, 1]


@pytest.mark.parametrize(
    "order, spread", [(i, s) for i in range(13) for s in (0.0, 1e-15, 1e-12)] + [(0, 0.01)]
)
def test_part_scale(order, spread):
    # Group 1 supplies the scale but no treated followers. Group 2 keeps the
    # pooled level varying. A weak link used to join groups 0 and 1.
    rng = np.random.default_rng(741791 + order)
    g, w, a, index = np.indices((3, 2, 2, 50)).reshape(4, -1)
    w[g == 1] = 0
    y = rng.uniform(1, 10, len(g))
    y[g == 0] *= 0.001
    tiny = (g == 0) & (w == 1)
    y[tiny] = (index[tiny] % 2) * spread
    if spread == 0.01:
        y[np.flatnonzero((g == 1) & (a == 0))[0]] = 2_000_000
    z = (g == 0) * (index % 2) * 1e-7
    d = pd.DataFrame({"G": g, "W": w, "A": a, "Y": y, "Z": z})
    units = np.ones(4)
    weights = np.ones(len(d))
    if order:
        d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)
        units = rng.choice([-1, 1], 4) * 10.0 ** rng.uniform(-2, 2, 4)
        weights = rng.uniform(0.5, 2, len(d))

    d["weight"] = weights

    def design(label, time, h):
        r = float(label == "r")
        g = h["G"].to_numpy(int)
        z = h["Z"].to_numpy(float)
        return (
            np.c_[
                np.full(len(g), r),
                r * (np.choose(g, [-1, 1, 0]) + 2 * z),
                r * (np.choose(g, [-1, 0, 1]) + z),
                np.full(len(g), 1 - r),
            ]
            * units
        )

    model = MSM(
        design=design,
        terms=("mean", "u", "v", "other"),
        design_kind="known",
        link="identity",
    )
    plans = {
        "r": DynamicRegimen("r", (lambda h: np.asarray(h["W"]),), rule_kind="known"),
        "never": 0,
    }
    result = LTMLE(
        plans,
        n_folds=1,
        random_state=0,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=(-1.0, 2_000_010.0 if spread == 0.01 else 12.0),
        msm=model,
    ).fit(
        d,
        treatment=["A"],
        baseline=["G", "W", "Z"],
        outcome="Y",
        weights="weight" if order else None,
    )
    e = result.estimates["msm_regimen[mean]"]

    assert e.inference == ("constant_node_plugin" if spread <= 1e-15 else "influence_curve")
    assert e.supplies_inference == (spread > 1e-15)


@pytest.mark.parametrize("claims", [0, 1, 2])
def test_rare_claims(claims):
    from sklearn.tree import DecisionTreeRegressor

    p = 1 / 2_000_000
    g = np.repeat([0, 1], [2000, 40])
    a = np.arange(len(g)) % 2
    y = 5 + (np.arange(len(g)) // 2 % 10) * 0.1
    rare = (g == 1) & (a == 1)
    y[rare] = 5.0
    y[np.flatnonzero(rare)[:claims]] += 2_000_000
    v = np.r_[np.linspace(-1, 1, 1000), np.linspace(-1, 1, 20)].repeat(2)
    data = pd.DataFrame({"A": a, "G": g, "Y": y, "V": v})

    def design(label, time, h):
        t = np.full(len(h), float(label == "always"))
        z = h.G.to_numpy(float) - p
        x = h.V.to_numpy(float)
        return np.c_[np.ones(len(h)), t, z, t * z, x, t * x, z * x, t * z * x]

    result = LTMLE(
        {"always": 1, "never": 0},
        n_folds=1,
        random_state=0,
        outcome_learner=DecisionTreeRegressor(max_depth=2, random_state=0),
        treatment_learner=LogisticRegression(),
        q_bounds=(-1.0, 2_000_010.0),
        msm=MSM(
            design=design,
            terms=("b", "a", "g", "ag", "v", "av", "gv", "agv"),
            design_kind="known",
            link="identity",
        ),
    ).fit(data, treatment=["A"], baseline=["G", "V"], outcome="Y")
    e = result.estimates["msm_regimen[a]"]
    assert e.inference == ("influence_curve" if claims else "constant_node_plugin")
    assert e.supplies_inference == bool(claims)


def test_single_precision_lines():
    rng = np.random.default_rng(0)
    a = rng.integers(2, size=600)
    w = rng.random(600) < 0.3
    v = rng.normal(50, 10, 600)
    y = np.clip(rng.normal(5, 1, 600) + 0.02 * (v - 50), 0, 10)
    y[(a == 1) & w] = 5.0
    g, x = w.astype("f"), v.astype("f")
    g, x = (g - g.mean()) / g.std(), (x - x.mean()) / x.std()
    data = pd.DataFrame({"A": a, "G": g, "X": x, "GX": g * x, "Y": y})

    def design(label, time, h):
        t = np.full(len(h), float(label == "always"))
        g, x, gx = (h[c].to_numpy(float) for c in ("G", "X", "GX"))
        return np.c_[np.ones(len(h)), t, g, x, gx, t * g, t * x, t * gx]

    result = LTMLE(
        {"always": 1, "never": 0},
        n_folds=1,
        random_state=0,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        q_bounds=(-1.0, 12.0),
        msm=MSM(
            design=design,
            terms=("b", "a", "g", "x", "gx", "ag", "ax", "agx"),
            design_kind="known",
            link="identity",
        ),
    ).fit(data, treatment=["A"], baseline=["G", "X", "GX"], outcome="Y")
    assert held(result) == {f"msm_regimen[{term}]" for term in ("a", "ag", "ax", "agx")}


@pytest.mark.parametrize("bad", [0.0, np.nan])
def test_block_failure(bad, monkeypatch):
    x = [[1, -1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1]]
    for slope in ([1, bad, 1, 1], [1, 1, 1, bad]):
        _, on, failed = parts(x, slope)
        assert on[-1, 0, 2]
        assert failed.tolist() == [slope[1] != 1, slope[1] != 1, False]

    def broken(*args):
        raise np.linalg.LinAlgError

    monkeypatch.setattr(np.linalg, "solve", broken)
    assert parts(x)[2].tolist() == [True, True, False]


def test_link_and_masses():
    from cleverly.msm import link_for

    x = np.c_[np.ones(3), [-1.0, 0.0, 1.0]]
    for link in ("identity", "log", "logit"):
        fn = link_for(link)
        slope = fn.slope(fn.inverse(x @ [0.75, 0.5]))
        assert parts(x, slope)[1][1, 0, 1] == (link != "identity")
    x = np.array([[1, 0], [1, 0.7], [1, 0.3]])
    for key in ("weights", "mass"):
        g, on, bad = parts(x, **{key: np.array([1, 1e8, 0])})
        assert not bad.any()
        assert g[0, 0] != g[1, 0] and g[2, 0] == -1
        assert on[1, 0].tolist() == [False, True]


@pytest.mark.parametrize("form", [None, "targeted", "one_step"])
@pytest.mark.parametrize("stochastic", [True, False])
def test_point(form, stochastic):
    from cleverly.estimators import TMLE, AdaptiveIPTW
    from cleverly.interventions import Rule, Static, Stochastic

    d = panel()
    rule = (
        Stochastic(lambda h: np.c_[1 - 0.5 * h["W"], 0.5 * h["W"]], "r", density_kind="known")
        if stochastic
        else Rule(lambda h: h["W"], "r", rule_kind="known")
    )
    options = {
        "interventions": [Static(1), rule],
        "estimands": ["ey_regime"],
        "random_state": 0,
        "treatment_learner": LogisticRegression(),
        "simultaneous": False,
    }
    kwargs = {}
    if form:
        est = AdaptiveIPTW(
            **options, form=form, cross_fit=False, reduced_outcome_learner=LinearRegression()
        )
        kwargs["treatment_probabilities"] = np.full((len(d), 2), 0.5)
    else:
        est = TMLE(**options, outcome_learner=LinearRegression(), q_bounds=(-1, 12))
    result = est.fit(
        d, outcome="Y", treatment="A", covariates=["W", "V"], strata="V", **kwargs
    ).single()
    flagged = {n for n, e in result.estimates.items() if e.inference == "constant_arm_cell_plugin"}
    assert flagged == {"ey_regime[r]", "ey_regime[r][V=0]", "ey_regime[r][V=1]"}
    assert result.estimates["ey_regime[always 1]"].supplies_inference


def test_identity_maps():
    from cleverly.interventions.policy import _identity_maps

    assignments = [(np.array([1.0, 0.0, 1.0]), np.array([[0, 1], [1, 1], [0, 0]]))]
    assert _identity_maps(assignments, np.array([True, True, False]))
    assert not _identity_maps(assignments, np.ones(3, bool))


def test_warning():
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static

    d = panel()
    with pytest.warns(Warning, match="r at horizon 1, visit 1, level 1.*value 5"):
        fit(d)
    with pytest.warns(Warning, match="arm 1.*value 5"):
        TMLE(
            interventions=[Static(1), Rule(lambda h: h["W"], "r", rule_kind="known")],
            estimands=["ey_regime"],
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            q_bounds=(-1, 12),
            random_state=0,
        ).fit(d, outcome="Y", treatment="A", covariates=["W", "V"])


@pytest.mark.parametrize("weighted", [False, True])
def test_stacked(weighted):
    from cleverly.interventions import Stochastic
    from cleverly.learners import GLM
    from cleverly.longitudinal import SequentialGComputation

    a, w = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], [150, 50, 50, 150], axis=0).T
    plan = Stochastic(lambda h: np.tile([0.75, 0.25], (len(h["W"]), 1)), "s", density_kind="known")
    y = np.where(a * w, 0.0, np.random.default_rng(389).uniform(9, 11, len(a)))
    wt = np.ones(400)
    c = np.ones(400)
    if weighted:
        wt = np.tile([0.0, 2.0, 0.5, 1.5, 1.0], 80)
        c[4::10] = 0
    x = np.column_stack((np.ones(400), w, a))
    v = wt * c
    b = np.array([1, np.average(w, weights=wt), 0.25])
    z = v * (x @ np.linalg.solve(x.T @ (v[:, None] * x), b))
    keep = abs(z) > 1e-10 * max(abs(z))
    for varying in [False, True]:
        y[256] = float(varying)
        d = pd.DataFrame({"A": a, "W": w, "Y": np.where(c, y, np.nan), "C": c, "wt": wt})
        result = SequentialGComputation(
            {"s": DynamicRegimen("s", (plan,))},
            outcome_learner=GLM(family="gaussian"),
            q_bounds=(-100, 2000),
            random_state=0,
        ).fit(
            d,
            outcome="Y",
            treatment=["A"],
            baseline=["W"],
            time_varying=[[]],
            weights="wt",
            censoring=["C"] if weighted else None,
        )
        np.testing.assert_array_equal(next(iter(result.fits.values()))._stacked_rows, keep)
        assert result.estimate.supplies_inference == varying


@pytest.mark.parametrize("method", ["iterated", "hazard", "ipw", "gcomp"])
def test_early_visit(method):
    from cleverly.learners import GLM
    from cleverly.longitudinal import SequentialGComputation, SequentialIPW

    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5), 1), rule_kind="known")
    g = np.random.default_rng(385)
    a, b = g.integers(2, size=(2, 800))
    w = g.random(800)
    y = g.binomial(1, 0.1, 800)
    z = np.where(y, np.nan, g.binomial(1, np.where(a, 0, 0.15)))
    d = pd.DataFrame({"A": a, "B": np.where(y, np.nan, b), "W": w, "Y": y, "Z": z})
    engine = {"ipw": SequentialIPW, "gcomp": SequentialGComputation}.get(method, LTMLE)
    opts = {}
    if method != "ipw":
        opts["outcome_learner"] = GLM()
    if method != "gcomp":
        opts["treatment_learner"] = GLM()
    if method in ("gcomp", "iterated"):
        opts["pseudo_learner"] = GLM(family="gaussian")
    if method == "hazard":
        opts.update(
            survival_model="hazard", targeting="one_step", outcome_learner=LogisticRegression()
        )
    result = engine({"r": rule}, random_state=0, n_folds=1, **opts).fit(
        d, outcome=["Y", "Z"], treatment=["A", "B"], baseline=["W"], time_varying=[[], []]
    )
    if method == "hazard":
        risk = result["risk_regimen[r @ t=2]"]
        assert risk.supplies_inference and risk.node.node_variance > 0
    else:
        assert held(result) == {"risk_regimen[r @ t=2]"}
    assert result.rmst("r", 2).supplies_inference


def test_derived(tmp_path):
    import cleverly
    from cleverly.longitudinal.estimator import _refit_bound

    result = fit(panel(), folds=5, repeats=3)
    assert held(result) == {"ey_regimen[r]", "ate_regimen[never vs r]"}
    name = "ey_regimen[r]"
    other = next(n for n in result.estimates if "never" in n and " vs " not in n)
    assert not result.contrast(lambda x: 100 * x[0], [name]).supplies_inference
    assert not result.ratio(name, other).supplies_inference
    for repeat in result._repeats:
        assert held(_refit_bound(result, repeat, (0.05, 1.0))) == held(result)
    path = tmp_path / "result.pkl"
    result.save(path)
    assert held(cleverly.load(path)) == held(result)


@pytest.mark.parametrize("point", [False, True])
def test_cluster_refits(point):
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static
    from cleverly.learners import GLM

    rng = np.random.default_rng(387)
    w = rng.random(800)
    a = rng.integers(2, size=800)
    on = (a == 1) & (w > 0.6)
    y = np.where(on, 0.0, rng.normal(size=800))
    y[np.flatnonzero(on)[0]] = 2
    d = pd.DataFrame({"A": a, "W": w, "Y": y, "id": np.arange(800) % 16})
    opts = {
        "cluster_variance": "jackknife",
        "n_folds": 5,
        "outcome_learner": GLM(),
        "treatment_learner": GLM(),
        "q_bounds": (-6, 6),
        "random_state": 0,
    }
    if point:
        r = (
            TMLE(
                interventions=[
                    Rule(lambda h: 1.0 * (h["W"] > 0.6), name="r", rule_kind="known"),
                    Static(0),
                ],
                cross_fit=True,
                **opts,
            )
            .fit(d, outcome="Y", treatment="A", covariates=["W"], id="id")
            .single()
        )
        e = r.estimates["ey_regime[r]"]
    else:
        rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.6),), rule_kind="known")
        e = (
            LTMLE({"r": rule}, **opts)
            .fit(d, outcome="Y", treatment=["A"], baseline=["W"], id="id")
            .estimate
        )
    assert e.supplies_inference
    assert not e.jackknife.failed_refits


@pytest.mark.parametrize("projected", [False, True])
def test_jackknife_keeps_level_withheld(projected):
    d = panel()
    d["id"] = d.index // 12
    kwargs = {"reference": "never"}
    withheld = {"ey_regimen[r]", "ate_regimen[r vs never]"}
    if projected:
        model = MSM(
            design=lambda label, t, h: np.full((len(h), 2), [label == "r", label != "r"], float),
            terms=("rule", "other"),
            design_kind="known",
            link="identity",
        )
        kwargs, withheld = {"msm": model}, {"msm_regimen[rule]"}
    result = LTMLE(
        {
            "r": DynamicRegimen("r", (lambda h: np.asarray(h["W"]),), rule_kind="known"),
            "never": 0,
        },
        n_folds=1,
        random_state=0,
        outcome_learner=LinearRegression(),
        treatment_learner=logistic_regression(C=np.inf),
        q_bounds=(-1.0, 12.0),
        cluster_variance="jackknife",
        **kwargs,
    ).fit(d, treatment=["A"], baseline=["W", "V"], outcome="Y", id="id")
    assert held(result) == withheld
    for name, estimate in result.estimates.items():
        assert (estimate.jackknife is None) is (name in withheld)


def test_projection_replay():
    d = panel()
    model = MSM(
        design=lambda label, t, h: np.full((len(h), 2), [label == "r", label != "r"], float),
        terms=("rule", "other"),
        design_kind="known",
        link="identity",
    )
    result = fit(d, msm=model)
    assert held(result) == {"msm_regimen[rule]"}
    curve = result.diagnostics.truncation_curve([result.config.g_bounds]).to_frame()
    assert list(curve.psi) == [e.psi for e in result.estimates.values()]


def recoded_fit(x, a, w, y, v, z):
    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5),), rule_kind="known")
    msm = MSM(design=lambda l, t, h: x, terms=tuple("abcde"[: x.shape[1]]), design_kind="known")
    return LTMLE(
        {"r": rule},
        msm=msm,
        n_folds=1,
        random_state=0,
        q_bounds=(-1.0, 2000.0),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(
        pd.DataFrame({"A": a, "W": w, "V": v, "Z": z, "Y": y}),
        outcome="Y",
        baseline=["V", "W", "Z"],
        treatment="A",
        time_varying=[[]],
    )


def test_recoding():
    counts = np.zeros(6, int)
    for i in range(40):
        rng = np.random.default_rng(938500 + i)
        a, v = rng.integers(2, size=(2, 400))
        w = rng.random(400)
        hot = (a == 1) & (v == 1) & (w > 0.5)
        y = np.where(hot, 1000 * rng.binomial(1, 0.01, 400), rng.gamma(2, 2.5, 400))
        z = rng.uniform(-1, 1, 400)
        for j, u in enumerate((v, v + 1, v - 0.3, v - v.mean(), (v - v.mean()) / v.std(), 0.1 * v)):
            g, on, bad = parts(np.c_[np.ones(400), u, z, u * z])
            assert not bad.any()
            assert np.array_equal(g[:, 0] == g[0, 0], v == v[0])
            assert on[:, 0, 1].all()
            result = recoded_fit(np.c_[np.ones(400), u, z, u * z], a, w, y, v, z)
            flat = np.ptp(y[hot]) == 0
            counts[j] += flat
            assert ("msm_regimen[b]" in held(result)) == flat
            assert result.estimates["msm_regimen[b]"].supplies_inference != flat
    assert counts.tolist() == [21] * 6


smooth = ["line", "quadratic", "additive", "logline", "sdrline", "ipsiline", "weighted"]
cost = [
    "three",
    "units",
    "masses",
    "ghosts",
    "regimens",
    "visits",
    "crossed",
    "loglines",
    "sdr",
    "tilt",
]
events = [
    law + "-" + method
    for law in ("survival", "competing")
    for method in ("iterated", "hazard", "hazard-lines")
]


@pytest.mark.parametrize("case", cost + events + smooth)
def test_blocks(case):
    for i in [0] if case in smooth else [0, 1]:
        check_case(case, i)


def check_case(case, i):
    from cleverly.longitudinal import Repeated
    from cleverly.longitudinal.estimator import CAUSE_INFIX

    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5),), rule_kind="known")
    event = case in events
    control = case in smooth
    n = 600
    rng = np.random.default_rng((3855100 if event else 3854100) + i)
    a, v = rng.integers(2, size=(2, n))
    w = rng.random(n)
    z = rng.uniform(-1, 1, n)
    g = rng.integers(3, size=n)
    df = pd.DataFrame({"A": a, "V": v, "W": w, "Z": z, "G": g})
    est = IPSI if case in ("tilt", "ipsiline") else SDR if case in ("sdr", "sdrline") else LTMLE
    follow = np.ones(n, bool) if est is IPSI else a == (w > 0.5)
    hot = (a == 1) & follow & (g == 2)
    last = 2 if event or case in ("visits", "crossed") else 1
    link = "logit" if event else "log" if case in ("loglines", "logline") else "identity"
    plans = {"r": Incremental(2.0) if est is IPSI else rule}
    opts = {}
    if case in ("regimens", "crossed"):
        plans["n"] = (0,)
    if event:
        comp = case.startswith("competing")
        u, q = rng.random((2, n))
        d = (u >= 0.9) & comp
        risk = (u >= 0.12) & ~d
        df["B"] = (u < 0.12).astype(float)
        df["Y"] = np.where(risk, q < np.where(hot, 0.008, 0.24), np.nan)
        outcome = ["B", "Y"]
        if comp:
            df["D"] = d.astype(float)
            df["F"] = np.where(risk, q >= 0.9, np.nan)
            outcome = {"first": outcome, "second": ["D", "F"]}
        if "iterated" in case:
            opts.update(pseudo_learner=LinearRegression())
        if "hazard" in case:
            opts.update(survival_model="hazard", targeting="one_step")
    else:
        rare = rng.binomial(1, 0.01, n)
        ordinary = rng.gamma(2, 2.5, n)
        df["Y"] = ordinary if control else np.where(hot, 1000 * rare, ordinary)
        df["B"] = rng.gamma(2, 2.5, n)
        outcome = "Y" if last == 1 else Repeated(["B", "Y"])
        opts.update(q_bounds=(0 if link == "log" else -1, 2000))

    def design(l, t, h):
        G, Z = np.asarray(h["G"]), np.asarray(h["Z"])
        I = np.ones_like(Z)
        if control:
            if case == "quadratic":
                return np.c_[I, Z, Z**2]
            if case == "additive":
                return np.c_[I, Z, h["V"]]
            return np.c_[I, Z]
        A, B = (G == 1) * 1.0, (G == 2) * 1.0
        if case == "units":
            A, B = A / 64, B * 64
        if case == "ghosts":
            B += 3 * (Z > 0.8)
        x = np.c_[I, A, B]
        if case in ("sdr", "loglines") or case.endswith("-lines"):
            x = np.c_[x, x * Z[:, None]]
        cols = [x * ((l, t) == ("r", last))]
        for label in plans:
            for j in range(1, last + 1):
                if (label, j) != ("r", last):
                    tail = np.c_[I, Z, Z**2] if case in ("regimens", "visits") else np.c_[I, Z]
                    cols.append(tail * ((label, j) == (l, t)))
        return np.column_stack(cols)

    def weights(l, t, h):
        Z = np.asarray(h["Z"])
        if case == "weighted":
            return 2 + Z
        if case == "ghosts":
            return (Z <= 0.8) * 1.0
        return np.choose(np.asarray(h["G"], int), [1.0, 1e-4, 1e4])

    if case in ("ghosts", "masses", "weighted"):
        opts_m = {"weights": weights, "weights_kind": "known"}
    else:
        opts_m = {}
    terms = tuple("abcdefghi"[: design("r", last, df).shape[1]])
    msm = MSM(design=design, terms=terms, design_kind="known", link=link, **opts_m)
    fitted = est(
        plans,
        msm=msm,
        n_folds=1,
        random_state=0,
        **opts,
        outcome_learner=LogisticRegression() if event else LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(
        df,
        outcome=outcome,
        baseline=["V", "W", "Z", "G"],
        treatment=["A"] if last == 1 else "A",
        time_varying=[[]] * last,
    )
    suffix = CAUSE_INFIX + "first" if case.startswith("competing") else ""
    target = "msm_regimen[" + ("b" if control else "c") + suffix + "]"
    base = "msm_regimen[a" + suffix + "]"
    assert fitted.estimates[base].supplies_inference
    assert (target in held(fitted)) == (not control and i == int(not event))
    if control or i != int(not event):
        assert fitted.estimates[target].supplies_inference


@pytest.mark.parametrize("point", [False, True])
def test_design_refits(point, monkeypatch):
    from cleverly import ReplicateDesign
    from cleverly.data import CausalData
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static
    from cleverly.longitudinal import LongitudinalData

    d = panel()
    d["wt"] = 1.0
    columns = tuple(f"jk{i}" for i in range(16))
    for j, col in enumerate(columns):
        d[col] = (np.arange(600) % 16 != j) * 16 / 15
    fields = {
        "outcome": "Y",
        "weights": "wt",
        "replicates": ReplicateDesign(columns=columns, type="JK1"),
    }

    def run(variance):
        options = {
            "replicate_variance": variance,
            "random_state": 0,
            "q_bounds": (-1.0, 12.0),
            "outcome_learner": LinearRegression(),
            "treatment_learner": LogisticRegression(),
            "simultaneous": False,
        }
        if point:
            data = CausalData.from_frame(d, treatment="A", covariates=["W", "V"], **fields)
            return (
                TMLE(
                    interventions=[Static(0), Rule(lambda h: h["W"], "r", rule_kind="known")],
                    cross_fit=False,
                    **options,
                )
                .fit(data)
                .single()
            )
        data = LongitudinalData.from_frame(d, treatment=["A"], baseline=["W", "V"], **fields)
        rule = DynamicRegimen("r", (lambda h: h["W"],), rule_kind="known")
        return LTMLE({"r": rule, "never": 0}, n_folds=1, **options).fit(data)

    target, other = (
        ("ey_regime[r]", "ey_regime[always 0]") if point else ("ey_regimen[r]", "ey_regimen[never]")
    )
    linear = run("linearized")[target]
    result = run("refit")
    full = result[target]
    with monkeypatch.context() as mp:
        mp.setattr(TMLE if point else LTMLE, "_check_levels", False)
        before = run("refit")[other]
    assert result[other].plugin_std_error == before.plugin_std_error
    assert result[other].ci == before.ci
    assert not full.supplies_inference and not linear.supplies_inference
    assert full.plugin_std_error == linear.plugin_std_error
    d.loc[d.index[(d.A == 1) & (d.W == 1)][0], "Y"] = 4.0
    varying = run("refit")[target]
    assert varying.supplies_inference
    assert not varying.replicate.failed_replicates


@pytest.mark.parametrize("fast", [True, False])
def test_bootstrap(fast):
    from cleverly.longitudinal import LongitudinalData

    d = panel()
    rule = DynamicRegimen("r", (lambda h: h["W"],), rule_kind="known")
    fields = {}
    opts = {}
    if fast:
        fields["treatment_probabilities"] = np.full((len(d), 1), 0.5)
        opts["pseudo_learner"] = LinearRegression()
    else:
        opts["treatment_learner"] = LogisticRegression()
    data = LongitudinalData.from_frame(
        d, outcome="Y", treatment=["A"], baseline=["W", "V"], **fields
    )
    r = LTMLE(
        {"r": rule, "never": 0},
        n_folds=1,
        n_bootstrap=10,
        random_state=1,
        q_bounds=(-1.0, 12.0),
        outcome_learner=LinearRegression(),
        **opts,
    ).fit(data)
    assert "ey_regimen[r]" in held(r)
    assert r.bootstrap.n_failed == 0


def test_isotonic_middle():
    from cleverly.longitudinal.estimator import _project_fits

    r = fit(panel())
    f = next(x for x in r.fits.values() if x.regimen.label == "r")
    assert f._level_hits
    fits = {
        str(i): replace(f, horizon=i, psi_scaled=y, _level_hits=f._level_hits if i == 1 else ())
        for i, y in enumerate([0.75, 0.5, 0.25], 1)
    }
    projected, moves = _project_fits(fits)
    assert len(moves) == 2
    assert all(item._level_hits == f._level_hits for item in projected.values())


def test_recoded_twins():
    rng = np.random.default_rng(3857200)
    transforms = [np.vstack([np.eye(4)[:2], rng.normal(size=(2, 4))]) for _ in range(24)]
    for seed in range(938500, 938506):
        g = np.random.default_rng(seed)
        a, v = g.integers(2, size=(2, 400))
        w = g.random(400)
        hot = (a == 1) & (v == 1) & (w > 0.5)
        y = np.where(hot, 1000 * g.binomial(1, 0.01, 400), g.gamma(2, 2.5, 400))
        z = g.uniform(-1, 1, 400)
        for matrix in transforms:
            x = np.c_[np.ones(400), v, z, v * z] @ matrix
            groups, loaded, bad = parts(x)
            assert not bad.any()
            assert np.array_equal(groups[:, 0] == groups[0, 0], v == v[0])
            for flat in [True, False]:
                y[hot] = 0 if flat else np.arange(1, hot.sum() + 1)
                if seed == 938500:
                    result = recoded_fit(x, a, w, y, v, z)
                    assert result.estimates["msm_regimen[a]"].supplies_inference
                    assert result.estimates["msm_regimen[b]"].supplies_inference != flat
                for j in range(2):
                    read = hot & loaded[:, 0, j]
                    assert bool(read.any() and np.ptp(y[read]) == 0) == (flat and j == 1)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("j", range(6))
def test_course(j, missing):
    from cleverly.estimators import TMLE
    from cleverly.interventions import ModifiedPolicy, Stochastic

    g = np.random.default_rng(392)
    n = 500
    a = g.integers(2, size=n)
    w = g.random(n)
    w[0] = 2
    a[0] = 0
    y = np.where(a, 0.0, g.normal(size=n))
    c = np.ones(n)
    if missing:
        c[:40] = 0
        y[:40] = np.nan
    d = pd.DataFrame({"A": a, "W": w, "Y": y, "C": c})
    kw = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 0,
        "q_bounds": (-10, 10),
    }
    node = [
        ModifiedPolicy("p", apply=fn, policy_kind="known")
        for fn in [
            lambda a, h: a,
            lambda a, h: np.where(h["W"] > 1, 0, a),
            lambda a, h: np.where(h["W"] > 1, 1 - a, a),
        ]
    ]
    node += [
        Incremental({0: 2.0, 1: 2.0}),
        Incremental(2.0),
        Stochastic(lambda h: np.full((len(h["W"]), 2), 0.5), "s", density_kind="known"),
    ]
    plan = node[j]
    key = "policies" if j < 3 else "incremental" if j < 5 else "interventions"
    point = (
        TMLE(**{key: [plan]}, cross_fit=False, missingness_learner=LogisticRegression(), **kw)
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            delta="C" if missing else None,
            treatment_probabilities=np.full((n, 2), 0.5) if j == 5 else None,
        )
        .single()
    )
    engine = IPSI if j in (3, 4) else LTMLE
    result = engine(
        {"r": plan if j != 5 else DynamicRegimen("r", (plan,))},
        n_folds=1,
        censoring_learner=LogisticRegression(),
        **kw,
    ).fit(
        d,
        outcome="Y",
        treatment=["A"],
        baseline=["W"],
        time_varying=[[]],
        censoring=["C"] if missing else None,
        treatment_probabilities=np.full((n, 1), 0.5) if j == 5 else None,
    )
    assert bool(held(result)) == (j not in (0, 3))
    assert any(e.inference == "constant_arm_cell_plugin" for e in point.estimates.values()) == bool(
        held(result)
    )


@pytest.mark.parametrize("delta", [0.0, 0.1])
@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize("alone", [False, True])
def test_mixed(delta, fitted, alone):
    """A fitted policy is read as the policy that each fold got, on a dose alone or with B."""
    from cleverly.interventions import FittedPolicy, JointPolicy, Shift

    j = Shift(delta, cap=None)
    if not alone:
        j = JointPolicy("j", components={"D": j}, policy_kind="known")
    # One fold in two moves the dose, which is enough.
    still = Shift(0.0, cap=None)
    if not alone:
        still = JointPolicy("j", components={"D": still}, policy_kind="known")
    choices = iter([still, j])
    node = FittedPolicy("f", fit=lambda _: next(choices), target="fold_average") if fitted else j
    rule = DynamicRegimen("r", (Shift(0.0, cap=None), node))
    g = np.random.default_rng(385)
    a, b = g.integers(2, size=(2, 400))
    w = g.random(400)
    d = pd.DataFrame(
        {"A": a, "B": b, "W": w, "D": g.normal(size=400), "Y": np.where(a, 0.0, g.normal(size=400))}
    )
    r = LTMLE(
        {"r": rule},
        n_folds=2 if fitted else 1,
        random_state=0,
        q_bounds=(-10, 10),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(
        d,
        outcome="Y",
        treatment=[["A"], ["D"] if alone else ["B", "D"]],
        continuous_treatment=["D"],
        baseline=["W"],
        time_varying=[[], []],
    )
    assert r.estimate.supplies_inference == (delta == 0)


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
@pytest.mark.parametrize("swap", [False, True])
def test_causes(model, swap, eliminate=False):
    g = np.random.default_rng(385)
    n = 800
    a = g.integers(2, size=n)
    w = g.random(n)
    on = (a == 1) & (w > 0.5)
    x, z = g.choice(3, size=(2, n), p=[0.8, 0.1, 0.1])
    z[on & (z == 1)] = 2
    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5),), rule_kind="known")
    frame = pd.DataFrame(
        {
            "A": a,
            "W": w,
            "R1": 1.0 * (x == 1),
            "D1": 1.0 * (x == 2),
            "R2": np.where(x, np.nan, z == 1 + swap),
            "D2": np.where(x, np.nan, z == 2 - swap),
        }
    )
    r = LTMLE(
        {"r": rule},
        n_folds=1,
        survival_model=model,
        random_state=0,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        pseudo_learner=LinearRegression() if model == "iterated_mean" else None,
    ).fit(
        frame,
        treatment="A",
        baseline=["W"],
        outcome={"R": ["R1", "R2"], "D": ["D1", "D2"]},
        eliminate=["D"] if eliminate else (),
        time_varying=[[], []],
    )
    assert len(held(r)) == 1
    name = next(iter(held(r)))
    if eliminate:
        assert name == "risk_regimen[r @ t=2]"
    else:
        assert ("D" if swap else "R") in name and "t=2" in name
    assert r.simultaneous is None or name not in r.simultaneous.bands
    if eliminate:
        return
    total = r.incidence_total()
    assert np.isnan(total.std_err.iloc[1])
    assert np.isfinite(total.std_err.iloc[0])


def test_whole_node():
    from tests.unit.test_boundary_node_variance import _frame, _learners

    data = _frame(quiet={0: (2,), 1: (2,)})
    plan = DynamicRegimen("r", (lambda h: h["W"],), rule_kind="known")
    estimates = []
    for enabled in (False, True):
        estimator = LTMLE({"r": plan, "treated": 1}, **_learners(False), n_folds=1, random_state=0)
        estimator._check_levels = enabled
        result = estimator.fit(data)
        estimates.append([result[f"risk_regimen[{label} @ t=2]"] for label in ("r", "treated")])
    for before, after in zip(*estimates, strict=True):
        assert before.node is not None and after.node is not None
        assert before.supplies_inference and after.supplies_inference
        assert before.plugin_std_error == after.plugin_std_error
        assert before.ci == after.ci


def test_hidden_outcomes():
    from unittest.mock import Mock

    from cleverly.longitudinal.sequential import constant_levels

    result = fit(panel())
    f = next(x for x in result.fits.values() if x.regimen.label == "r")
    data = Mock(wraps=result.data)
    data.treatment = result.data.treatment
    data.treatment_levels = result.data.treatment_levels
    data.weights = result.data.weights.copy()
    data.is_survival = False
    y = result.data.outcome_at(1).copy()
    data.outcome_at.return_value = y
    i, j, k = np.flatnonzero((f.steps[0].clever != 0) & (data.treatment[:, 0] == 1))[:3]
    observed = np.ones(len(y), bool)
    data.uncensored_through.return_value = observed
    data.weights[i] = 0
    observed[j] = False
    y[i] = 1e30
    y[j] = 7.0
    assert constant_levels(data, f)
    y[k] = 7.0
    assert not constant_levels(data, f)


def test_loaded_endpoints():
    x = np.tile([-1, 0, 1], 2)
    v = np.repeat([0, 1], 3)
    groups, loaded, bad = parts(np.c_[np.ones(6), v, x, v * x])
    assert not bad.any()
    assert loaded[:, 0, 3].tolist() == [True, False, True, True, False, True]
    values = np.array([0, 10, 0, 1, 2, 3])
    assert [np.ptp(values[loaded[:, 0, 3] & (groups[:, 0] == groups[i, 0])]) for i in [0, 3]] == [
        0,
        2,
    ]


def test_separable():
    from tests.unit.test_separable_effects_law import LongitudinalData, _fit, _law, _name

    law = _law()
    frame = law.frame().sample(frac=1, random_state=91)

    def run():
        result = _fit(LongitudinalData.from_frame(frame, **law.fit_columns()))
        return result.estimates[_name("sep", "relapse", 3)]

    original = run()
    frame.loc[(frame.A == 0) & frame.R3.notna(), "R3"] = 0.0
    other = run()
    assert original.supplies_inference and other.supplies_inference
    assert (original.psi, original.std_error) == (other.psi, other.std_error)
    frame.loc[(frame.A == 1) & frame.R3.notna(), "R3"] = 0.0
    assert not run().supplies_inference


@pytest.mark.parametrize("collaborative", [False, True])
def test_static_survival(collaborative, monkeypatch):
    from cleverly.longitudinal.estimator import _SequentialEstimator
    from tests.unit import test_survival_ctmle as ct
    from tests.unit import test_survival_drtmle as dr

    d = dr.sample_frame(600, 385, n_times=3)
    d.loc[(d.A == 1) & (d.time == 3), "event"] = 0
    data = dr.container(d)

    def run():
        return ct._fit(data, dr.glm()) if collaborative else dr.fit(data, n_folds=5)

    current = run()
    assert not any(f._level_hits for f in current.fits.values())
    if collaborative:
        assert current["ate_regimen[a1 vs a0 @ t=1]"].inference == "working_mechanism_plugin"
    monkeypatch.setattr(_SequentialEstimator, "_check_levels", False)
    original = run()
    for name, e in current.estimates.items():
        old = original[name]
        assert (e.inference, e.psi, e.plugin_std_error) == (
            old.inference,
            old.psi,
            old.plugin_std_error,
        )


@pytest.mark.parametrize("reverse", [True, False])
def test_natural_visit(reverse):
    from cleverly.interventions import Shift

    g = np.random.default_rng(32100)
    a, b = g.integers(2, size=(2, 400))
    y = np.where(b, 0.0, g.gamma(2, 2.5, 400))
    d = pd.DataFrame({"W": g.normal(size=400), "A": a, "B": b, "Y": y})
    order = -1 if reverse else 1
    plan = (1, Shift(0.0, cap=None))[::order]
    r = LTMLE(
        {"r": DynamicRegimen("r", plan)},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=1,
        q_bounds=(-1, 3000),
        random_state=0,
    ).fit(d, outcome="Y", treatment=list("AB")[::order], baseline=["W"], time_varying=[[], []])
    assert held(r) == {"ey_regimen[r]"}


def test_real_projection_band():
    from sklearn.dummy import DummyRegressor

    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.75),), rule_kind="known")
    g = np.random.default_rng(8)
    n = 240
    w = g.random(n)
    a = g.integers(2, size=n)
    y = g.binomial(1, 0.05 + 0.7 * w)
    z = np.where(y, np.nan, g.binomial(1, 0.02, n))
    u = np.where((y == 1) | (z == 1), np.nan, g.binomial(1, 0.3, n))
    r = LTMLE(
        {"r": rule, "never": 0},
        isotonic=True,
        random_state=0,
        n_folds=1,
        outcome_learner=LogisticRegression(),
        pseudo_learner=DummyRegressor(),
        treatment_learner=LogisticRegression(),
    ).fit(
        pd.DataFrame({"W": w, "A": a, "Y": y, "Z": z, "U": u}),
        outcome=["Y", "Z", "U"],
        treatment="A",
        baseline=["W"],
        time_varying=[[], [], []],
        treatment_probabilities=np.full((n, 1), 0.5),
    )
    assert not r.rmst("r", 3).supplies_inference
    assert not r.rmst("r", 3, versus="never").supplies_inference
    assert r.isotonic_moves
    assert {"risk_regimen[r @ t=1]", "risk_regimen[r @ t=2]"} <= held(r)
    assert r.simultaneous is not None
    assert not set(r.simultaneous.bands) & held(r)
    assert "risk_regimen[r @ t=3]" in r.simultaneous.bands


def test_unpooled_slope():
    rng = np.random.default_rng(3856100)
    a = rng.integers(2, size=600)
    w, z = rng.uniform(size=(2, 600))
    y = np.where((a == 1) & (w > 0.5), 0.0, rng.gamma(2, 2.5, 600))

    def design(label, t, h):
        u = np.asarray(h["Z"])
        return np.c_[np.ones_like(u), (0.5 + u) * {"n": -1, "r": 0, "a": 1}[label]]

    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5),), rule_kind="known")
    result = LTMLE(
        {"n": (0,), "a": (1,), "r": rule},
        msm=MSM(design=design, terms=("base", "slope"), link="identity", design_kind="known"),
        n_folds=1,
        random_state=0,
        q_bounds=(-1, 2000),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(
        pd.DataFrame({"A": a, "W": w, "Z": z, "Y": y}),
        outcome="Y",
        treatment=["A"],
        baseline=["W", "Z"],
        time_varying=[[]],
    )
    assert held(result) == {"msm_regimen[base]"}
    assert result["msm_regimen[slope]"].supplies_inference


def test_separation_distinct():
    from cleverly.longitudinal.estimator import _separated
    from cleverly.longitudinal.sequential import constant_nodes

    r = fit(panel(0, True), binary=True)
    f = next(f for f in r.fits.values() if f.regimen.label == "r")
    assert f._level_hits
    assert not constant_nodes(f) and not _separated(f)


def test_repeated():
    from cleverly.longitudinal import Repeated

    d = panel()
    d["B"] = np.arange(len(d)) % 2
    d["early"] = d.index % 13
    rule = DynamicRegimen("r", (lambda h: h["W"], 1), rule_kind="known")
    r = LTMLE(
        {"r": rule},
        n_folds=1,
        random_state=0,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        q_bounds=(-1.0, 14.0),
    ).fit(
        d,
        treatment=["A", "B"],
        baseline=["W", "V"],
        outcome=Repeated(["early", "Y"]),
        time_varying=[[], []],
    )
    assert [e.inference == "constant_node_plugin" for e in r.estimates.values()] == [False, True]


def test_fold_separation():
    from cleverly.interventions import DoseQuantile, Shift
    from cleverly.longitudinal.estimator import _separated
    from cleverly.longitudinal.sequential import constant_nodes
    from tests.unit import _tuned_sweep_kinds as kinds

    d = kinds.lawq.sample(400, 3)
    d["A1"] = (d.A1 > 0.5).astype(float)
    rule = DynamicRegimen(
        "r", (Shift(0.0, cap=None), Shift(1.0, cap=DoseQuantile(0.5), target="fold_average"))
    )

    def run():
        return LTMLE([rule], **kinds._panel(n_folds=5)).fit(
            d, **{**kinds.PANEL_COLUMNS, "continuous_treatment": ["A2"]}
        )

    initial = run()
    d.loc[(np.asarray(initial.folds.assignment) == 1) | (d.A1 == 1), "Y"] = 0.0
    result = run()
    f = next(iter(result.fits.values()))
    assert _separated(f)
    assert f._level_hits
    assert not constant_nodes(f)


def test_riesz():
    from cleverly.riesz.longitudinal import RieszLTMLE

    result = fit(panel(), RieszLTMLE, folds=5)
    assert held(result) == {"ey_regimen[r]", "ate_regimen[never vs r]"}


def test_weighted_policy():
    from cleverly.estimators import TMLE
    from cleverly.interventions import ModifiedPolicy

    d = panel()
    d["weight"] = 1.0
    i = d.index[(d.A == 1) & (d.W == 1)][0]
    d.loc[i, "weight"] = 0.0
    d.loc[i, "Y"] = 7.0
    policy = ModifiedPolicy("r", apply=lambda a, h: a * h["W"], policy_kind="known")
    opts = {
        "random_state": 0,
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "q_bounds": (-1, 12),
    }
    point = (
        TMLE(policies=[policy], cross_fit=False, **opts)
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V"], weights="weight")
        .single()
    )
    assert point["ey_policy[r]"].inference == "constant_arm_cell_plugin"
    # Policy-weighted variance admits neither sampling weights nor bands.
    result = LTMLE(
        {"r": policy}, n_folds=1, variance="policy_weighted", simultaneous=False, **opts
    ).fit(panel(), outcome="Y", treatment=["A"], baseline=["W", "V"])
    assert held(result) == {"ey_regimen[r]"}


def test_warning_unresolved(monkeypatch):
    from cleverly import _model_scope

    original = _model_scope._row_support

    def failed(*args):
        groups, loadings, unresolved = original(*args)
        unresolved[0] = True
        return groups, loadings, unresolved

    monkeypatch.setattr(_model_scope, "_row_support", failed)
    d = panel()
    d.loc[d.A == 1, "Y"] = d.index[d.A == 1] % 10

    def design(label, t, h):
        return np.tile([float(label == "r"), float(label == "never")], (len(h["W"]), 1))

    model = MSM(design=design, design_kind="known", terms=("first", "other"), link="identity")
    with pytest.warns(
        Warning, match="first. Could not determine which rows this coefficient reads"
    ):
        result = fit(d, msm=model)
    assert held(result) == {"msm_regimen[first]"}


@pytest.mark.parametrize("calibrated", [False, True])
def test_retarget(calibrated):
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static

    d = panel()
    d["wt"] = 1.0
    i = d.index[(d.A == 1) & (d.W == 1)][0]
    d.loc[i, ["Y", "wt"]] = [4.0, 0.0]
    r = (
        TMLE(
            interventions=[Static(1), Rule(lambda h: h["W"], "r", rule_kind="known")],
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-1, 12),
            repeats=3,
            n_folds=5,
            calibrate_propensity=calibrated,
            simultaneous=False,
        )
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V"], weights="wt")
        .single()
    )
    for draw in r._repeats:
        retargeted, _ = r.estimator.retarget(r.data, draw.nuisance, estimands=["ey_regime"])
        for estimates in (draw.estimates, retargeted, r.estimates):
            assert estimates["ey_regime[r]"].inference == "constant_arm_cell_plugin"
            assert estimates["ey_regime[always 1]"].supplies_inference
    assert not r["ate_regime[r vs always 1]"].supplies_inference


@pytest.mark.parametrize("form", ["targeted", "one_step"])
def test_missing_point(form):
    from cleverly.estimators import AdaptiveIPTW
    from cleverly.interventions import Rule, Static

    d = panel()
    d["Delta"] = (d.index % 10 != 0).astype(int)
    d.loc[d.Delta == 0, "Y"] = np.nan
    r = (
        AdaptiveIPTW(
            form=form,
            interventions=[Static(1), Rule(lambda h: h["W"], "r", rule_kind="known")],
            missingness_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            reduced_outcome_learner=LinearRegression(),
            cross_fit=False,
            random_state=0,
            simultaneous=False,
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V"],
            delta="Delta",
            treatment_probabilities=np.full((len(d), 2), 0.5),
        )
        .single()
    )
    assert r["ey_regime[r]"].inference == "estimated_mechanism_plugin"


def test_partition_weights(monkeypatch):
    import scipy.linalg.lapack

    a = panel().V.to_numpy()
    x = np.c_[np.ones(len(a)), 0.7 * a]
    wt = np.where(a, 1e8, 1.0)
    seen = []
    dgeqp3 = scipy.linalg.lapack.dgeqp3
    cond = np.linalg.cond

    def pivot(m, **kwargs):
        seen.append(m.T.copy())
        return dgeqp3(m, **kwargs)

    def condition(m):
        seen.append(m.copy())
        return cond(m)

    monkeypatch.setattr(scipy.linalg.lapack, "dgeqp3", pivot)
    monkeypatch.setattr(np.linalg, "cond", condition)
    for weights, mass in [(None, None), (wt, None), (None, wt)]:
        _, on, bad = parts(x, weights=weights, mass=mass)
        assert not bad.any()
        assert not on[a == 1, 0, 0].any() and on[a == 1, 0, 1].all()
    assert len(seen) == 6
    assert all(np.array_equal(m, x / abs(x).max(0)) for m in seen)


def test_partition_pivots(monkeypatch):
    from scipy.linalg import qr

    inverse = np.linalg.inv
    selected = []

    def record(rows):
        selected.append(rows)
        return inverse(rows)

    monkeypatch.setattr(np.linalg, "inv", record)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 5))
    tied = rng.permutation(np.r_[np.eye(5), -np.eye(5)])
    for design in (x, tied, np.c_[x, x[:, 0]]):
        parts(design)
        scaled = design / abs(design).max(0)
        pivots = qr(scaled.T, mode="r", pivoting=True)[1][: scaled.shape[1]]
        np.testing.assert_array_equal(selected.pop(), scaled[pivots])


def test_early_empty():
    from tests.unit.test_boundary_node_variance import _frame, _learners

    data = _frame(quiet={0: (1,), 1: (1, 2)})
    rule = DynamicRegimen("r", (lambda h: h["W"],), rule_kind="known")
    estimator = LTMLE({"r": rule}, **_learners(False), n_folds=1, random_state=0)
    result = estimator.fit(data)
    estimator._check_levels = False
    before = estimator.fit(data)
    first = "risk_regimen[r @ t=1]"
    second = "risk_regimen[r @ t=2]"
    assert result[first].node is not None
    assert result[first].inference == before[first].inference
    assert result[first].plugin_std_error == before[first].plugin_std_error
    assert result[second].inference == "constant_node_plugin"
    assert before[second].supplies_inference


def test_learned():
    from cleverly.estimators import TMLE
    from cleverly.interventions import Static
    from cleverly.interventions.learned import FrozenLearnedRule

    d = panel()
    rule = FrozenLearnedRule(treat=d.W.to_numpy(dtype=np.int8), levels=(0.0, 1.0))
    result = (
        TMLE(
            learned_rule=rule,
            interventions=[Static(1, name="all")],
            estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-1, 12),
            n_folds=5,
            simultaneous=False,
        )
        .fit(d, outcome="Y", treatment="A", covariates=["W", "V"])
        .single()
    )
    assert [e.inference for name, e in result.estimates.items() if "learned" in name] == [
        "constant_arm_cell_plugin"
    ] * 2
    assert len([e for e in result.estimates.values() if e.supplies_inference]) == 1


@pytest.mark.parametrize("study", ["s-l2", "s-l3"])
@pytest.mark.parametrize("resolve", [False, True])
def test_design_selector(monkeypatch, study, resolve):
    import sys

    from tests.studies import few_cluster_longitudinal_looks as looks
    from tests.studies import few_cluster_longitudinal_msm as msm

    spec = looks.designs.S_L2 if study == "s-l2" else msm.S_L3
    selected = spec.designs[:2]
    args = [
        "looks",
        study,
        "--shard",
        "0",
        "--shards",
        "1",
        "--output",
        "out",
        "--scratch",
        "tmp",
        "--timing",
        "times",
        "--gates",
        "gates",
    ]
    if resolve:
        args.extend(["--resolve", "run"])
    for name in reversed(selected):
        args.extend(["--only", name])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(pd, "read_csv", lambda _: pd.DataFrame({"design": spec.designs}))
    calls = []

    def check(chosen, **settings):
        calls.append(chosen.designs)
        for key in ("timing", "table"):
            assert tuple(settings[key].design) == selected
        return []

    monkeypatch.setattr(looks, "run_resolution" if resolve else "run_shard", check)
    looks.main()
    assert calls == [selected]
    args.extend(["--only", "absent"])
    with pytest.raises(SystemExit):
        looks.main()
    assert calls == [selected]


@pytest.mark.parametrize("case", ["mixed", "scale", "lines", "lines3"])
def test_separate_lines(case):
    g = np.random.default_rng(38500)
    a, v = g.integers(2, size=(2, 400))
    w = g.random(400)
    hot = (a == 1) & (v == 1) & (w > 0.5)
    y = np.where(hot, 1000 * g.binomial(1, 0.01, 400), g.gamma(2, 2.5, 400))
    z = g.uniform(-1, 1, 400)
    x = np.c_[np.ones(400), v]
    if case in ("mixed", "scale"):
        x = np.c_[x, (1 - v) * z * (1000 if case == "scale" else 1)]
    else:
        x = np.c_[x, z, v * z]
        if case == "lines3":
            x = np.c_[x, v * z**2]
    blocks, _, bad = parts(x)
    assert not bad.any() and np.array_equal(blocks[:, 0] == blocks[0, 0], v == v[0])
    for flat in (True, False):
        y[hot] = 0 if flat else np.arange(hot.sum())
        result = recoded_fit(x, a, w, y, v, z)
        assert result.estimates["msm_regimen[a]"].supplies_inference
        assert ("msm_regimen[b]" in held(result)) == flat
        assert result.estimates["msm_regimen[b]"].supplies_inference != flat


@pytest.mark.parametrize("case", ["saturated", "partial", "indicators"])
def test_hazard_blocks(case):
    from cleverly.longitudinal.sequential import scored_rows

    def design(l, t, h):
        v, z = np.asarray(h["V"]), np.asarray(h["Z"])
        i = np.ones_like(v)
        if case == "indicators":
            return np.c_[(1 - v) * (t == 2), v * (t == 2), (1 - v) * (t == 1), v * (t == 1)]
        return np.c_[i, v * (t == 2), i * (t == 1), (v if case == "saturated" else z) * (t == 1)]

    rule = DynamicRegimen("r", (lambda h: 1.0 * (h["W"] > 0.5),), rule_kind="known")
    model = MSM(design=design, terms=tuple("abcd"), link="logit", design_kind="known")
    observed = set()
    for seed in range(38500, 38530):
        g = np.random.default_rng(seed)
        a, v = g.integers(2, size=(2, 400))
        w, z = g.random((2, 400))
        early = g.binomial(1, 0.15, 400)
        hot = (v == 1) & (a == 1) & (w > 0.5)
        y = np.where(early, np.nan, g.binomial(1, np.where(hot, 0.01, 0.25)))
        frame = pd.DataFrame({"A": a, "V": v, "W": w, "Z": z, "B": early, "Y": y})
        result = LTMLE(
            {"r": rule},
            msm=model,
            n_folds=1,
            random_state=0,
            survival_model="hazard",
            targeting="one_step",
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
        ).fit(
            frame,
            outcome=["B", "Y"],
            treatment="A",
            baseline=["V", "W", "Z"],
            time_varying=[[], []],
        )
        flat = np.ptp(y[hot & (early == 0)]) == 0
        observed.add(bool(flat))
        assert ("msm_regimen[b]" in held(result)) == flat
        assert result.estimates["msm_regimen[a]"].supplies_inference
        f = next(f for f in result.fits.values() if f.horizon == 2)
        assert np.array_equal(scored_rows(result.data, f), (a == (w > 0.5)) & (early == 0))
        if case == "indicators":
            assert held(result) == ({"msm_regimen[b]"} if flat else set())
    assert observed == {True, False}


def test_joint_treatment():
    from cleverly.interventions import JointPolicy, ModifiedPolicy
    from cleverly.longitudinal.sequential import constant_levels

    d = panel()
    d.loc[(d.A == 1) & (d.V == 1), "Y"] = 5.0
    d.loc[(d.A == 1) & (d.V == 0), "Y"] = np.arange(len(d))[(d.A == 1) & (d.V == 0)] % 10
    policy = JointPolicy(
        "pair",
        components={
            "V": ModifiedPolicy("flip", apply=lambda a, h: 1 - np.asarray(a), policy_kind="known")
        },
        policy_kind="known",
    )
    r = LTMLE(
        {"r": DynamicRegimen("r", (policy,))},
        n_folds=1,
        random_state=0,
        q_bounds=(-1, 12),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
    ).fit(d, outcome="Y", treatment=[["A", "V"]], baseline=["W"], time_varying=[[]])
    assert held(r) == {"ey_regimen[r]"}
    hits = constant_levels(r.data, next(iter(r.fits.values())))
    assert len(hits) == 1 and hits[0][1] == (1, 1)


@pytest.mark.parametrize("mode", ["pooled", "joint", "one", "later"])
def test_hazard_routes(mode, monkeypatch):
    import cleverly.longitudinal.joint as joint
    from cleverly.learners.torch import TDTransformer
    from tests.unit._joint_seam_support import fit_kwargs, shipped_stub, simulate

    h = 1 if mode == "one" else 3
    frame = simulate(1200, n_nodes=h, censor=False)
    frame.loc[(frame.A1 == 1) & frame[f"A{h}"].notna(), f"Y{h}"] = 0.0
    rule = DynamicRegimen("r", (lambda x: 1.0 * (x["W1"] > 0),) + (1,) * (h - 1), rule_kind="known")
    opts = {"n_folds": 5, "random_state": 7, "horizons": (h,)}
    if mode != "joint":
        opts.update(
            survival_model="hazard",
            targeting="one_step",
            hazard_pooling="pooled" if mode == "pooled" else "node",
        )
    columns = fit_kwargs(h, censor=False)
    if mode == "pooled":
        columns.update(treatment="A1", time_varying=[[]] * h)
        rule = DynamicRegimen("r", (lambda x: 1.0 * (x["W1"] > 0),), rule_kind="known")
    result = LTMLE(
        {"r": rule},
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        pseudo_learner=LinearRegression() if mode in ("later", "joint") else None,
        **opts,
    ).fit(frame, **columns)
    if mode == "joint":
        monkeypatch.setattr(joint, "fit_networks", shipped_stub(result))
        result = LTMLE({"r": rule}, joint_learner=TDTransformer(), **opts).fit(frame, **columns)
    if mode == "one":
        risk = result["risk_regimen[r @ t=1]"]
        assert risk.supplies_inference and risk.node.node_variance > 0
    else:
        assert held(result) == {f"risk_regimen[r @ t={h}]"}


@pytest.mark.parametrize("model", ["iterated_mean", "hazard"])
def test_removed_cause(model):
    test_causes(model, False, True)


@pytest.mark.parametrize("option", ["plain", "weighted", "cluster", "missing", "strata"])
def test_point_second_paths(option, tmp_path):
    import cleverly
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static

    d = panel()
    kwargs = {}
    if option == "weighted":
        d["weight"] = 1.0 + d.V
        d.loc[d.index[(d.A == 1) & (d.W == 1)][0], ["weight", "Y"]] = [0.0, 4.0]
        kwargs["weights"] = "weight"
    if option == "cluster":
        d["id"] = d.index // 5
        kwargs["id"] = "id"
    if option == "missing":
        d["obs"] = (d.index % 10 != 0).astype(int)
        d.loc[d.obs == 0, "Y"] = np.nan
        kwargs["delta"] = "obs"
    if option == "strata":
        kwargs["strata"] = "V"
    est = TMLE(
        interventions=[Static(1), Rule(lambda h: h["W"], "r", rule_kind="known")],
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        missingness_learner=LogisticRegression(),
        cross_fit=False,
        n_bootstrap=10,
        simultaneous=False,
        q_bounds=(-1.0, 12.0),
        random_state=1,
    )
    r = est.fit(d, outcome="Y", treatment="A", covariates=["W", "V"], **kwargs).single()
    assert r.bootstrap.n_failed == 0
    path = tmp_path / "point.pkl"
    r.save(path)
    loaded = cleverly.load(path)
    target = "ey_regime[r]"
    assert loaded[target].inference == r[target].inference == "constant_arm_cell_plugin"
    assert loaded["ey_regime[always 1]"].ci == r["ey_regime[always 1]"].ci
    again, _ = loaded.estimator.retarget(loaded.data, loaded.nuisance, estimands=["ey_regime"])
    assert again[target].inference == r[target].inference


@pytest.mark.parametrize("option", ["weighted", "cluster", "missing"])
@pytest.mark.parametrize("fast", [True, False])
def test_panel_second_paths(option, fast, tmp_path):
    import cleverly
    from cleverly.longitudinal.estimator import _refit_bound

    d = panel()
    kwargs = {}
    if option == "weighted":
        d["weight"] = 1.0 + d.V
        d.loc[0, ["weight", "Y"]] = [0.0, 4.0]
        kwargs["weights"] = "weight"
    if option == "cluster":
        d["id"] = d.index // 5
        kwargs["id"] = "id"
    if option == "missing":
        d["obs"] = (d.index % 10 != 0).astype(int)
        d.loc[d.obs == 0, "Y"] = np.nan
        kwargs["censoring"] = ["obs"]
    opts = {}
    if fast:
        if option == "weighted":
            kwargs["mechanism_law"] = "target"
        kwargs["treatment_probabilities"] = np.full((len(d), 1), 0.5)
        opts["pseudo_learner"] = LinearRegression()
    else:
        opts["treatment_learner"] = LogisticRegression()
    rule = DynamicRegimen("r", (lambda h: h["W"],), rule_kind="known")
    r = LTMLE(
        {"r": rule, "never": 0},
        n_folds=1,
        random_state=1,
        n_bootstrap=10,
        outcome_learner=LinearRegression(),
        censoring_learner=LogisticRegression(),
        q_bounds=(-1.0, 12.0),
        **opts,
    ).fit(d, outcome="Y", treatment=["A"], baseline=["W", "V"], time_varying=[[]], **kwargs)
    assert r.bootstrap.n_failed == 0
    path = tmp_path / "panel.pkl"
    r.save(path)
    loaded = cleverly.load(path)
    assert held(r) == held(loaded) == {"ey_regimen[r]", "ate_regimen[never vs r]"}
    assert held(_refit_bound(loaded, loaded.repeats[0], (0.05, 1.0))) == held(r)


def _level_pair():
    result = fit(panel(0, True), binary=True, reference="never")
    return result, next(e for e in result.estimates.values() if e.components)


def _screen(e, hits=(True, False)):
    from cleverly.inference.influence import _level_difference

    a, b = e.components

    def hold(a, hit):
        if not hit:
            return a
        return replace(
            a,
            inference="constant_node_plugin",
            _before_level=a,
            _level_hits=("visit 1, level 1, value 0 (2 units)",),
        )

    return _level_difference(e, (hold(a, hits[0]), hold(b, hits[1])), "constant_node_plugin")


@pytest.mark.parametrize("levels", [2, 3])
def test_level_pair_reach(levels):
    from scipy.stats import norm

    from cleverly.inference._hidden import Node, PolicyRecord, Population
    from tests.unit.test_asymmetric_default import _arms

    j = np.arange(4 * levels)
    a = j % levels
    s = j < 2 * levels
    g = np.full((len(j), levels), 1 / levels)
    y = np.where(s & (a == levels - 1), 0.0, (j // levels) % 2)
    q = np.full_like(g, 0.5)
    q[s, -1] = 0.0
    node = Node(a, g, g, np.ones_like(s))
    p = Population(j, np.ones(len(j)), y, (1, None), (node,))

    def rec(ch):
        u = np.zeros_like(g)
        u[:, 0] = 1 - ch
        u[:, -1] = ch
        return PolicyRecord(p, (u,), (q,), (y - q[j, a],), final_score=levels * u[j, a])

    left, right, e = _arms(1, n=len(j), share=1)
    for other, mass in [(rec(s * 0.0), 0.5), (rec(0.4 * s), 0.3), (rec(np.ones_like(y)), 0.0)]:
        expected = ((1 - 0.025**0.5) * mass / norm.isf(0.025)) ** 2
        for u, v in [(rec(s * 1.0), other), (other, rec(s * 1.0))]:
            ordinary = replace(e, components=(replace(left, _record=u), replace(right, _record=v)))
            x = _screen(
                ordinary,
                tuple(not np.all(t.chances[0][:, -1] == t.chances[0][0, -1]) for t in (u, v)),
            )
            assert x.supplies_inference and x._added == pytest.approx(expected, abs=1e-15)
            assert (x.std_error, x.ci, x.pvalue) == (
                ordinary.std_error,
                ordinary.ci,
                ordinary.pvalue,
            )


def test_level_pair_records():
    from tests.unit.test_correlated_contrast_interval import _pair

    _, e = _level_pair()
    assert e.supplies_inference
    a, b = e.components
    r = b._record
    for part in [
        None,
        a._record,
        replace(r, population=replace(r.population, rows=r.population.rows[::-1])),
        replace(r, population=replace(r.population, target=(2, None))),
        replace(r, population=replace(r.population, target=(1, "other"))),
    ]:
        assert not replace(e, components=(a, replace(b, _record=part))).supplies_inference
    assert not replace(e, components=(replace(a, _record=None), b)).supplies_inference
    assert not replace(e, components=None).supplies_inference
    assert not replace(e, outcome_family="gaussian").supplies_inference
    assert not _screen(_pair(shared=False)).supplies_inference
    x = _pair()
    u, v = x.components
    dead = replace(u._record.population, weights=np.r_[0.0, np.ones(99)])
    chances = u._record.chances[0].copy()
    chances[0] = [0.5, 0.5]
    x = replace(
        x,
        components=(
            replace(u, _record=replace(u._record, population=dead)),
            replace(v, _record=replace(v._record, population=dead, chances=(chances,))),
        ),
    )
    assert not _screen(x).supplies_inference
    # A compatible record from another fit has the same row numbers.
    _, other = _level_pair()
    assert not replace(e, components=(a, other.components[1])).supplies_inference


def test_level_pair_limit():
    from tests.unit.test_asymmetric_default import _arms
    from tests.unit.test_level_bound import crossing

    x, y = crossing()
    left, right, e = _arms(719058627, n=64, share=1)
    e = replace(e, components=(replace(left, _record=x), replace(right, _record=y)))
    amount = _screen(e, (True, True))._added
    assert amount > 0
    for shift in (0.0, 5e-10, 2e-9):
        f = 1.3 * (1 + shift)
        x = _screen(replace(e, variance=amount / (f * f - 1)), (True, True))
        assert x.supplies_inference and x._added == amount and x._flag
        assert x._hidden_factor == pytest.approx(f)


def test_level_pair_veto():
    from tests.unit.test_correlated_contrast_interval import _pair

    result, e = _level_pair()
    assert e.supplies_inference
    a, b = e.components
    assert not a.supplies_inference
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("cleverly.longitudinal.estimator._separated", lambda f: f.regimen.label == "r")
        separated, missing = _level_pair()
        assert not missing.supplies_inference
        assert not separated.contrast(lambda p: p[0] - p[1], [a.name, b.name]).supplies_inference
    for arms in [(a, b), (b, a)]:
        for kind in ("rr", "or"):
            ratio = result.ratio(*(p.name for p in arms), kind=kind)
            assert ratio._restored and ratio._hidden == ratio._added > 0
            assert ratio.components is None
            assert not separated.ratio(*(p.name for p in arms), kind=kind).supplies_inference
    for i in range(2):
        parts = list(_pair().components)
        parts[i] = replace(parts[i], inference="separated_score_plugin")
        x = replace(_pair(), components=tuple(parts))
        assert not _screen(x).supplies_inference


@pytest.mark.parametrize("long,weighted", [(False, False), (False, True), (True, False)])
def test_level_pair_folds(monkeypatch, long, weighted):
    from tests.unit import test_fold_average_record as f

    def partition(self, data, seed=None):
        return f.Folds(assignment=f.OWNER, n_folds=3)

    for cls in f.TMLE, f._SequentialEstimator:
        monkeypatch.setattr(cls, "_folds", partition)
        monkeypatch.setattr(cls, "_exempt_fold_floor", True)
    d = f._frame(weighted)
    policy = f._alternate(f.KEEP, f.ZERO, f.KEEP)
    opts = {
        "n_folds": 3,
        "random_state": 1,
        "simultaneous": False,
        "outcome_learner": f.DummyClassifier(),
        "reference": "zero",
    }
    if long:
        est = LTMLE(
            [DynamicRegimen("alt", (policy,)), DynamicRegimen("zero", (f.ZERO,))],
            pseudo_learner=f.DummyRegressor(),
            **opts,
        )
        r = est.fit(
            d,
            treatment=["A"],
            baseline=["W"],
            outcome="Y",
            weights="w",
            mechanism_law="target",
            treatment_probabilities={"A": {j: np.full(f.N, 0.5) for j in (0, 1)}},
        )
    else:
        est = f.TMLE(policies=[policy, f.ZERO], treatment_learner=f.DummyClassifier(), **opts)
        r = est.fit(d, treatment="A", covariates=["W"], outcome="Y", weights="w").single()
    e = next(x for x in r.estimates.values() if x.components)
    assert e._added > 0 and bool(e.supplies_inference) == long
    assert ("hidden_std_err" in e.to_dict()) == long
    if long:
        # The fold-averaged variance stays at every spacing and in either order of the risks.
        from tests.unit.test_level_bound import _gain
        from tests.unit.test_restricted_mean_estimand import _same_units

        names = [p.name for p in e.components]
        for d in (1.0, 2.0, 30.0, 1e-6):
            forward, backward = _gain(r.estimates, names, d), _gain(r.estimates, names[::-1], d)
            _same_units(e, forward, d)
            assert forward.std_error == pytest.approx(d * e.std_error, rel=1e-11)
            assert backward.std_error == pytest.approx(d * e.std_error, rel=1e-11)
            assert backward.ci == pytest.approx([-d * x for x in e.ci[::-1]], rel=1e-9)
    if not long:
        assert e.plugin_std_error == np.sqrt(e.variance)
        assert e.variance_source != "hidden_variance"
        assert r.covariance([e.name])[0, 0] == pytest.approx(e.variance, abs=1e-15)
        from cleverly.exceptions import CapabilityError

        for attr in ("std_error", "ci", "pvalue"):
            with pytest.raises(CapabilityError):
                getattr(e, attr)


def test_level_pair_saved(monkeypatch, tmp_path):
    import cleverly
    from cleverly.longitudinal.estimator import _refit_bound
    from cleverly.plotting._core import estimate_interval

    r, e = _level_pair()
    off = fit(panel(0, True), binary=True, reference="never", off=True)
    path = tmp_path / "fit.pkl"
    r.save(path)
    saved = cleverly.load(path)
    x = saved[e.name]
    assert x.supplies_inference and x._added > 0
    assert x._restored and not x.components[0].supplies_inference
    expected = off[e.name]
    assert (x.std_error, x.ci, x.pvalue) == (e.std_error, e.ci, e.pvalue)
    assert x.std_error > expected.std_error
    assert x.support == e.support and x.support.reason != expected.support.reason
    assert x.to_dict()["hidden_std_err"] == np.sqrt(x._added)
    assert (estimate_interval(x).lower, estimate_interval(x).upper) == x.ci
    names = [p.name for p in x.components]
    for order, limits in [(names, x.ci), (names[::-1], tuple(-v for v in x.ci[::-1]))]:
        later = saved.contrast(lambda p: p[0] - p[1], order)
        assert later.ci == pytest.approx(limits) and later._added == x._added
    assert not saved.contrast(lambda p: 100 * p[0], [x.name]).supplies_inference
    assert not saved.contrast(lambda p: p[0] - p[1], [x.name, names[1]]).supplies_inference
    from cleverly.inference.results import smooth_contrast

    both = {"a": x, "b": replace(x, name="b")}
    assert not smooth_contrast(both, lambda p: p[0] - p[1], list(both), n=x.n).supplies_inference

    def replay(fitted):
        return _refit_bound(fitted, fitted.repeats[0], (0.15, 1.0)).estimates[x.name]

    assert replay(saved).ci == replay(r).ci and replay(saved).std_error >= replay(off).std_error

    means = {n: saved[n] for n in names}
    later = smooth_contrast(means, lambda p: p[0] - p[1], names, n=x.n)
    assert later.ci == pytest.approx(x.ci)
    # A new level is read again, and the stored difference is not built a second time.
    ninety = smooth_contrast(means, lambda p: p[0] - p[1], names, n=x.n, alpha=0.1)
    with monkeypatch.context() as patch:
        patch.setattr("cleverly.inference.influence._level_difference", None)
        later = smooth_contrast(
            dict(saved.estimates), lambda p: p[0] - p[1], names, n=x.n, alpha=0.1
        )
    assert later.alpha == 0.1 and later._restored
    assert later.ci == pytest.approx(ninety.ci) and later.ci != pytest.approx(x.ci)
    assert not saved.contrast(lambda p: 100 * (p[0] - p[1]), names).supplies_inference


def test_level_pair_family():
    from cleverly.exceptions import CapabilityError
    from cleverly.inference.influence import bootstrap_is_diagnostic
    from cleverly.inference.multiplier import band_member, simultaneous_bands
    from cleverly.inference.node_variance import NodeLoadings, NodeVariance

    _, paid = _level_pair()
    n = paid.n
    w = np.full((n, 1, 1), np.sqrt(2 * n * paid._added))
    node = NodeVariance(
        NodeLoadings(("a",), w, (1,), False, n, (), decision=w / 2), np.ones(1), paid.variance
    )
    zero = replace(paid, node=node, variance=node.variance)
    assert zero.supplies_inference and zero._added == 0
    assert replace(paid, components=paid.components)._added > 0
    for item in [zero, paid]:
        neighbor = paid.components[1]
        assert [x.name for x in (item, neighbor) if band_member(x)] == [neighbor.name]
        assert bootstrap_is_diagnostic(item)
        with pytest.raises(CapabilityError):
            simultaneous_bands([item, neighbor])


def test_level_pair_reader():
    from tests.studies import x334_fits as f

    # Registered keys belong to the separate replay. Exercise both reader paths here.
    r, paid = _level_pair()
    hidden = replace(paid, components=None)
    assert not hidden.supplies_inference
    assert f.c.measure("low_correlation", 1, (r.data.outcome,), hidden, 2.0)["withheld"]
    r, e = _level_pair()
    row = f.c.measure("low_correlation", 1, (r.data.outcome,), e, 2.0)
    assert not row["withheld"] and not row["covered"] and "mover_covered" in row


def test_level_pair_whole_family():
    from tests.studies import x334_fits as f
    from tests.studies.evidence.simultaneous import joint_coverage_rows

    spec = next(s for s in f.cells(f.h.STUDY.slug) if s.key == "root_n_and_efficiency-n_1000")
    d = f.h.law.LAW.draw(spec.n, spec.seed(772))
    r = f.h._estimator(spec.fit, spec.config, True).fit(d, **f.h.law.LAW.columns())
    e = r[f.h.contrast_name("rule", 3)]
    assert e.supplies_inference and not e.components[0].supplies_inference
    assert set(r.simultaneous.bands) == set(r.estimates) - {e.name, e.components[0].name}
    assert set(f.Family(r).simultaneous.bands) == set(r.simultaneous.bands)
    truth = {n: v.psi for n, v in r.estimates.items()}
    band, _ = joint_coverage_rows(
        r,
        truth,
        tuple(r.estimates),
        label="multinode_curve",
        replicate=772,
        n=spec.n,
        requested=spec.count,
        pointwise_critical=1.96,
    )
    assert not band["covered"]


def _event_paths(share=0.3, *, off=False, ones=False, outside=False, boot=0, repeats=1):
    from cleverly.interventions import Stochastic

    i = np.arange(2400)
    a = i % 2
    frame = pd.DataFrame({"W": i // 2 % 2, "wt": np.where(i == 1, 1e-9, 1.0 + i % 3)})
    alive = np.ones(len(i), bool)
    for k in (1, 2, 3):
        b = np.where(i % 47 == k, 1 - a, a) if k > 1 else a
        frame[f"A{k}"] = np.where(alive, b, np.nan)
        c = (i % 43 != 3) if k == 2 else i >= 0
        frame[f"C{k}"] = np.where(alive, c, np.nan)
        alive &= c
        y = (i % 17 == k + 4) & ((a == 0) | (k == 2))
        if k == 3 and ones:
            y = a == 0
        if k == 3 and outside:
            y |= (a == 1) & (i // 2 % 2 == 1)
        frame[f"Y{k}"] = np.where(alive, y, np.nan)
        alive &= ~y

    def plan(name, p):
        def coin(h):
            x = np.where(np.asarray(h["W"]) == 1, 0 if outside else p, p)
            return np.c_[1 - x, x]

        def keep(h):
            x = np.asarray(h["A1"])
            return np.c_[1 - x, x]

        return DynamicRegimen(
            name,
            tuple(
                Stochastic(d, str(k), density_kind="known")
                for k, d in enumerate([coin, keep, keep])
            ),
        )

    est = LTMLE(
        {"one": plan("one", share), "two": plan("two", 0.5)},
        n_bootstrap=boot,
        repeats=repeats,
        n_folds=5 if repeats > 1 else 1,
        random_state=721332,
        simultaneous=False,
        survival_model="hazard",
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
    )
    est._check_levels = not off
    return est.fit(
        frame,
        treatment=["A1", "A2", "A3"],
        outcome=["Y1", "Y2", "Y3"],
        censoring=["C1", "C2", "C3"],
        baseline=["W"],
        weights="wt",
    )


def test_hazard_paid_paths(tmp_path):
    import cleverly
    from cleverly.exceptions import CapabilityError
    from cleverly.inference.influence import bootstrap_is_diagnostic
    from cleverly.inference.multiplier import band_member, simultaneous_bands
    from cleverly.longitudinal.estimator import _refit_bound

    result = _event_paths(boot=10)
    ordinary = _event_paths(off=True)
    path = tmp_path / "risk.pkl"
    result.save(path)
    saved = cleverly.load(path)
    names = ["risk_regimen[two @ t=3]", "risk_regimen[one @ t=3]"]
    for name in names:
        p, ref = saved[name], ordinary[name]
        assert p._level_hits and p.supplies_inference
        assert (p.std_error, p.ci, p.pvalue, p.support.label) == (
            ref.std_error,
            ref.ci,
            ref.pvalue,
            ref.support.label,
        )
        assert p.node.node_variance == ref.node.node_variance > 0
        assert not band_member(p) and bootstrap_is_diagnostic(p)
    with pytest.raises(CapabilityError):
        simultaneous_bands([saved[n] for n in names])
    replay = _refit_bound(saved, saved.repeats[0], (0.01, 1.0))
    assert replay.estimates[names[0]].supplies_inference
    scaled = saved.contrast(lambda p: p[0] * 2, names[:1])
    assert scaled.std_error == pytest.approx(2 * saved[names[0]].std_error)
    assert scaled.node.node_variance == pytest.approx(4 * saved[names[0]].node.node_variance)
    product = saved.contrast(lambda p: p[0] * p[1], names)
    assert product.ci == pytest.approx(ordinary.contrast(lambda p: p[0] * p[1], names).ci)
    from cleverly.inference.delta import Transform

    log = saved.contrast(lambda p: p[0], names[:1], scale="level", transform=Transform.log())
    assert log.node.node_variance == pytest.approx(
        saved[names[0]].node.node_variance / saved[names[0]].psi ** 2
    )
    diff = saved.contrast(lambda p: p[0] - p[1], names)
    assert diff._restored and all(p.supplies_inference for p in diff.components)
    d = "ate_regimen[two vs one @ t=3]"
    assert diff.ci == pytest.approx(saved[d].ci)
    from cleverly.inference.results import smooth_contrast

    # Two paid means do not override a stored pair veto.
    refused = replace(saved[d], inference="constant_node_plugin", _level_loss=None)
    records = {**saved.estimates, d: refused}
    for order in (names, names[::-1]):
        later = smooth_contrast(records, lambda x: x[0] - x[1], order, n=saved.n)
        assert not later.supplies_inference
    assert not saved.contrast(lambda p: p[0] - p[1], [d, d.replace("=3", "=1")]).supplies_inference


def test_hazard_difference_transform():
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    fit = _event_paths()
    maps = (Transform.range_logit(-1, 1), Transform("asinh", np.arcsinh, np.sinh))
    for t in (1, 3):
        a, b = [f"risk_regimen[{k} @ t={t}]" for k in ("one", "two")]
        key = f"ate_regimen[two vs one @ t={t}]"
        assert fit[key]._restored
        held = replace(fit[key], inference="constant_node_plugin", _level_loss=None)
        refused = replace(fit, estimates={**fit.estimates, key: held})
        for names in ([a, b], [b, a]):
            for result in (fit, refused):
                plain = result.contrast(_subtract, names)
                assert plain.supplies_inference == (result is fit)
                for transform in maps:
                    direct = result.contrast(_subtract, names, transform=transform)
                    later = transform_estimate(plain, transform)
                    assert not direct.supplies_inference
                    assert direct.inference == later.inference
                    assert direct.psi == later.psi == plain.psi
                    assert direct.support == later.support
            for w in (2.0, -2.0):
                scaled = refused.contrast(lambda x, w=w: w * (x[0] - x[1]), names)
                assert scaled.inference == held.inference


@pytest.mark.parametrize(
    "fn, gradient, unused",
    [
        (lambda x: x[0] - x[2], None, True),
        (lambda x: x[0] - x[1], lambda x: [1 + 5.01e-10, -1 + 5.01e-10], False),
        (lambda x: (20 + x[0]) - (20 + x[1]), None, False),
        (lambda x: (10000 + x[0]) - (10000 + x[1]), None, False),
        (None, None, True),
    ],
    ids=["unused", "rounded", "cancelled", "large_shift", "linear"],
)
def test_hazard_pair_refusal(fn, gradient, unused):
    from cleverly.inference import Transform
    from cleverly.inference.results import linear_functional, transform_estimate

    fit = _event_paths()
    a, b = [f"risk_regimen[{k} @ t=3]" for k in ("two", "one")]
    key = "ate_regimen[two vs one @ t=3]"
    held = replace(fit[key], inference="constant_node_plugin", _level_loss=None)
    result = replace(fit, estimates={**fit.estimates, key: held})
    transform = Transform.range_logit(-1, 1)
    for names in ([a, b], [b, a]):
        if unused:
            names.insert(1, "risk_regimen[two @ t=1]")
        if fn is None:
            weights = dict(zip(names, (2, 0, -2), strict=True))
            plain = linear_functional(
                result.estimates, weights, n=fit.n, name="d", scale="difference"
            )
        else:
            plain = result.contrast(fn, names, gradient=gradient)
            direct = result.contrast(fn, names, gradient=gradient, transform=transform)
            assert direct.inference == held.inference
        assert plain.inference == held.inference
        assert transform_estimate(plain, transform).inference == held.inference


def test_hazard_other_contrasts():
    from cleverly.inference import Transform

    fit = _event_paths()
    for t in (1, 3):
        names = [f"risk_regimen[{k} @ t={t}]" for k in ("one", "two")]
        arms = {k: replace(fit[k], _before_level=None) for k in names}
        control = replace(fit, estimates={**fit.estimates, **arms})
        for fn, keys, options in (
            (lambda x: x[0] / x[1], names, {"scale": "ratio"}),
            (lambda x: x[0] / x[1], names, {"transform": Transform.log()}),
            (lambda x: x[0], names[:1], {"scale": "level", "transform": Transform.logit()}),
            (lambda x: x.prod(), names, {}),
            (lambda x: x[0] - 2 * x[1], names, {}),
            (lambda x: x[0] - x[1] + 0.1, names, {}),
        ):
            actual = fit.contrast(fn, keys, **options)
            expected = control.contrast(fn, keys, **options)
            np.testing.assert_equal(actual.to_dict(), expected.to_dict())
            np.testing.assert_array_equal(actual.influence_curve, expected.influence_curve)


def test_hazard_coverage_by_row():
    from cleverly.longitudinal.estimator import _covered_levels
    from cleverly.longitudinal.sequential import boundary_coefficient, scored_rows

    result = _event_paths(1e-7)
    key = "one @ t=3"
    fit = result.fits[key]
    p = result[f"risk_regimen[{key}]"]
    assert p.supplies_inference and len(fit._level_hits) == 3
    assert not result["risk_regimen[one @ t=2]"]._level_hits
    assert result["risk_regimen[one @ t=1]"].supplies_inference
    (cell,) = [b for b in fit.hazard_boundary if b.time == 3]
    coeff = boundary_coefficient(fit, 3)
    assert 0 < coeff[1] < 1e-14 and scored_rows(result.data, fit)[1]
    wrong = cell.rows.copy()
    wrong[1], wrong[0] = False, True
    assert wrong.sum() == cell.rows.sum()
    for edit in [
        {"rows": wrong},
        {"order": None},
        {"mass": None},
        {"time": 2},
        {"value": 1.0},
    ]:
        changed = replace(
            fit,
            hazard_boundary=tuple(
                b._replace(**edit) if b is cell else b for b in fit.hazard_boundary
            ),
        )
        assert not _covered_levels(result.data, changed, p)
    loads = p.node.loadings
    bad = loads.loadings.copy()
    bad[1, loads.levels.index(p.name), loads.times.index(3)] = 0
    other = replace(p, node=replace(p.node, loadings=replace(loads, loadings=bad)))
    assert not _covered_levels(result.data, fit, other)


@pytest.mark.parametrize("mode", ["ones", "outside"])
def test_hazard_partial_payment(mode):
    r = _event_paths(**{mode: True})
    key = "risk_regimen[one @ t=3]"
    p = r[key]
    assert p._before_level.supplies_inference and p.node.node_variance > 0
    assert not p.supplies_inference
    assert not r.contrast(lambda x: x[0] * 2, [key]).supplies_inference
    assert r["risk_regimen[one @ t=1]"].supplies_inference
    if mode == "ones":
        from cleverly.longitudinal.estimator import _covered_levels

        # Even an erroneous zero tag on the full cell cannot clear an all-event level.
        fit = r.fits["one @ t=3"]
        cells = tuple(b._replace(value=0.0) for b in fit.hazard_boundary)
        assert not _covered_levels(r.data, replace(fit, hazard_boundary=cells), p._before_level)


def test_hazard_repeat_veto():
    r = _event_paths(repeats=3)
    key = "risk_regimen[one @ t=3]"
    assert _event_paths()[key].supplies_inference
    assert all(not draw.estimates[key].supplies_inference for draw in r._repeats)
    assert not r[key].supplies_inference
    assert not r.contrast(lambda p: p[0] * 2, [key]).supplies_inference


@pytest.mark.parametrize("value,late", [(0, False), (1, False), (0, True)])
def test_four_hazard_followers(value, late):
    n = 2400
    i = np.arange(n + n // 6 + 28)
    small = i >= n + n // 6
    frame = pd.DataFrame(
        {"W": i // 7 % 100 == 1, "L": small.astype(int), "A": (i % 7 == 6).astype(int)}
    )
    frame = pd.concat([frame.assign(B=1), frame.assign(B=0)], ignore_index=True)
    frame["C1"] = frame["C2"] = 1
    frame.loc[len(frame) - 1, "C2"] = 0
    frame["Y1"] = 0
    frame["Y2"] = 0.0
    frame.loc[(frame.B == 1) & (frame.L == 0) & (frame.A == 0) & (frame.index % 57 == 0), "Y2"] = (
        1.0
    )
    frame.loc[(frame.B == 1) & (frame.L == 1) & (frame.A == 1), "Y2"] = value
    frame.loc[len(frame) - 1, "Y2"] = np.nan
    rule = DynamicRegimen("mix", (1, lambda h: h["L"]), rule_kind="known")
    r = LTMLE(
        {"mix": rule},
        n_folds=1,
        random_state=721336,
        simultaneous=False,
        survival_model="hazard",
        targeting="one_step" if late else "iterative",
        pseudo_learner=LinearRegression() if late else None,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        censoring_learner=LogisticRegression(),
    ).fit(
        frame,
        treatment=["B", "A"],
        outcome=["Y1", "Y2"],
        censoring=["C1", "C2"],
        baseline=["W"] if late else ["W", "L"],
        time_varying=[[], ["L"]] if late else None,
    )
    p = r["risk_regimen[mix @ t=2]"]
    from cleverly.longitudinal.sequential import constant_levels

    assert constant_levels(r.data, r.fits["mix @ t=2"]) == ((2, 1, value, 4),)
    assert p.supplies_inference == (value == 0 and not late)


def test_hazard_unseen_uses_binomial(monkeypatch):
    from cleverly.longitudinal import estimator

    p = _event_paths()["risk_regimen[one @ t=3]"]
    narrow = p.node.influence_variance + p.node.decision_variance
    assert narrow < p.variance
    shift = (np.sqrt(narrow) + np.sqrt(p.variance)) / 4
    original = estimator.UnseenShifts

    def between(names, shifts, *args):
        shifts[names.index(p.name)] = shift
        return original(names, shifts, *args)

    monkeypatch.setattr(estimator, "UnseenShifts", between)
    checked = _event_paths()[p.name]
    assert not checked.supplies_inference
    assert not checked._before_level.supplies_inference


def _transform_fit(route, hit=True, *, stratified=False):
    from cleverly.estimators import TMLE
    from cleverly.interventions import Rule, Static, Stochastic

    i = np.arange(1200)
    w, a = i % 2, (i // 2) % 2
    y = ((i // 4 * 37 + w * 7 + a * 5) % 101 < 30 + 10 * w + 20 * a).astype(float)
    y[(a == 1) & (w == 1)] = 0
    if not hit:
        y[3] = 1  # One event among followers leaves a positive variance addition.
    d = pd.DataFrame({"W": w, "A": a, "V": (i // 4) % 7, "Y": y})
    if route == "long":
        return fit(d, binary=True, reference="never", simultaneous=False)

    rule = (
        Stochastic(lambda h: np.c_[1 - 0.5 * h["W"], 0.5 * h["W"]], "r", density_kind="known")
        if route == "coin"
        else Rule(lambda h: h["W"], "r", rule_kind="known")
    )
    if stratified:
        d = pd.concat([d.assign(S=j) for j in (0, 1)], ignore_index=True)
    return (
        TMLE(
            interventions=[Static(0), rule],
            estimands=["ey_regime", "ate_regime"] if stratified else ["ey_regime"],
            reference="always 0" if stratified else None,
            cross_fit=False,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=987643,
            simultaneous=False,
        )
        .fit(
            d,
            outcome="Y",
            treatment="A",
            covariates=["W", "V", "S"] if stratified else ["W", "V"],
            strata="S" if stratified else None,
        )
        .single()
    )


def _positive_pair(f):
    return sorted(
        (k for k, e in f.estimates.items() if e.scale == "level"), key=lambda k: -f[k].psi
    )


def _subtract(p):
    return p[0] - p[1]


def _slopes(p):
    return [1.0, -1.0]


@pytest.mark.parametrize("route", ["rule", "coin", "long"])
@pytest.mark.parametrize("hit", [True, False])
def test_level_pair_transform(route, hit):
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    f = _transform_fit(route, hit)
    names = _positive_pair(f)
    d = f.contrast(_subtract, names, gradient=_slopes)
    assert d.supplies_inference and d._added > 0
    direct = f.contrast(_subtract, names, gradient=_slopes, transform=Transform.log())
    later = transform_estimate(d, Transform.log())
    assert later.inference == direct.inference
    if hit:
        expected = "constant_node_plugin" if route == "long" else "constant_arm_cell_plugin"
        assert not later.supplies_inference and later.inference == expected
        assert f[names[1]]._derived_inference == expected
        assert f[names[1]].supplies_inference == (route != "coin")
    else:
        assert direct._added > 0
        assert later._added == pytest.approx(direct._added, rel=1e-12)
        assert later.ci == pytest.approx(direct.ci, rel=1e-12)


def test_level_pair_transform_separate():
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    f = _transform_fit("rule")
    d = f.contrast(_subtract, _positive_pair(f), gradient=_slopes)
    assert d._restored
    held = replace(d, inference="separated_score_plugin")
    assert transform_estimate(held, Transform.log()).inference == held.inference


def test_level_pair_contrast_separate():
    from cleverly.inference.results import smooth_contrast

    _, d = _level_pair()
    assert d._restored
    held = replace(d, inference="separated_score_plugin")
    scaled = smooth_contrast({"d": held}, lambda p: 2 * p[0], ["d"], n=d.n)
    assert scaled.inference == held.inference


def test_level_pair_transform_saved(tmp_path):
    import cleverly
    from cleverly.inference import Transform
    from cleverly.inference.results import transform_estimate

    f = _transform_fit("long")
    path = tmp_path / "fit.pkl"
    f.save(path)
    loaded = cleverly.load(path)
    names = _positive_pair(loaded)
    d = loaded.contrast(_subtract, names, gradient=_slopes)
    assert d._restored
    assert transform_estimate(d, Transform.log()).inference == "constant_node_plugin"


def test_level_pair_transform_retarget():
    from cleverly.inference import Transform
    from cleverly.inference.results import smooth_contrast, transform_estimate

    f = _transform_fit("rule")
    items, _ = f.estimator.retarget(f.data, f.repeats[0].nuisance, estimands=["ey_regime"])
    d = smooth_contrast(items, _subtract, _positive_pair(f), gradient=_slopes, n=f.n)
    assert d._restored
    assert transform_estimate(d, Transform.log()).inference == "constant_arm_cell_plugin"


def test_level_pair_median():
    from cleverly.inference import Transform, median_estimates
    from cleverly.inference.results import transform_estimate

    f = _transform_fit("coin")
    d = f.contrast(_subtract, _positive_pair(f), gradient=_slopes)
    assert d._restored
    draws = [{"d": d}] * 3
    median = median_estimates(draws)["d"]
    assert median.inference == "constant_arm_cell_plugin"
    with pytest.raises(ValueError):
        transform_estimate(median, Transform.log())
    mapped = transform_estimate(d, Transform.log())
    assert median_estimates([{"d": mapped}] * 3)["d"].inference == median.inference
    assert d.supplies_inference


def test_level_pair_transform_draws():
    from cleverly.inference import Transform
    from cleverly.inference.results import median_derived

    f = _transform_fit("coin")
    d = f.contrast(_subtract, _positive_pair(f), gradient=_slopes)
    assert d._restored
    mapped = median_derived([{"d": d}] * 3, lambda draw: draw["d"], transform=Transform.log())
    assert mapped.inference == "constant_arm_cell_plugin"


def test_level_pair_transform_band():
    from cleverly.exceptions import CapabilityError
    from cleverly.inference import Transform
    from cleverly.inference.multiplier import band_member, simultaneous_bands
    from cleverly.inference.results import transform_estimate

    f = _transform_fit("long")
    names = _positive_pair(f)
    d = f.contrast(_subtract, names, gradient=_slopes)
    mapped = transform_estimate(d, Transform.log())
    assert not band_member(mapped)
    with pytest.raises(CapabilityError):
        simultaneous_bands([mapped, f[names[0]]], random_state=987643)


def test_level_pair_embedded():
    f = _transform_fit("rule", stratified=True)
    pooled = f["ate_regime[r vs always 0]"]
    assert pooled.supplies_inference and pooled._added > 0
    for s in (0, 1):
        key = f"ate_regime[r vs always 0][S={s}]"
        names = [f"ey_regime[{arm}][S={s}]" for arm in ("r", "always 0")]
        direct = f.contrast(_subtract, names, gradient=_slopes)
        assert direct.inference == "constant_arm_cell_plugin"
        assert f[key].inference == direct.inference
        assert f.contrast(lambda p: 100 * p[0], [key]).inference == direct.inference


def test_level_pair_split_mean():
    from cleverly.interventions.learned import mean_over_splits

    _, d = _level_pair()
    assert d._restored
    # Only the last split carries the level refusal. Copying the first status loses it.
    plain = replace(d, components=None, _level_loss=None, _level_records=())
    draws = [{"d": part} for part in (plain, plain, d)]
    mean = mean_over_splits(draws, variance=lambda curve: curve.var() / len(curve))
    assert mean["d"].inference == "constant_node_plugin"
