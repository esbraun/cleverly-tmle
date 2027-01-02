"""Derived inference after complete failure of the followers of a regimen."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.longitudinal as L
from cleverly import ReplicateDesign
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, LongitudinalError
from cleverly.inference.delta import Transform
from cleverly.interventions import Incremental, Stochastic
from cleverly.longitudinal import estimator as E
from cleverly.msm import MSM
from tests.conftest import FAST_KWARGS
from tests.discrete_law_longitudinal import CellMeans


def rule(h):
    return np.asarray(h["W"], int)


PLANS = {"rule": L.DynamicRegimen("rule", (rule,), rule_kind="known"), "ctl": 0}
STATIC = {"rule": 1, "ctl": 0}


def panel(n=20, *, static=False, visits=2, causes="PQ"):
    w, a, i = np.indices((2, 2, n)).reshape(3, -1)
    f = a == w
    if static:
        a = f.astype(int)
    t = np.where(
        f,
        1 + i * visits // n,
        np.where(i < n // 5, 1, np.where(i < 2 * n // 5, visits, visits + 1)),
    )
    d = pd.DataFrame({"W": w, "A": a, "wt": 1.0, "cl": np.arange(len(w)) % 50})
    for k in range(1, visits + 1):
        for j, c in enumerate(causes):
            d[c + str(k)] = ((t <= k) & (i % len(causes) == j)).astype(int)
    return d


def fit(d, *, plans=PLANS, causes="PQ", visits=2, method=L.LTMLE, hazard=False, **kw):
    opts = dict(
        FAST_KWARGS,
        n_folds=1,
        reference="ctl",
        horizons=list(range(1, visits + 1)),
        treatment_learner=LogisticRegression(random_state=408003),
        outcome_learner=LogisticRegression(random_state=408002),
        random_state=408004,
    )
    if hazard:
        opts.update(
            survival_model="hazard", competing_learner=LogisticRegression(random_state=408015)
        )
    else:
        opts.update(pseudo_learner=LinearRegression())
    cols = {
        k: kw.pop(k)
        for k in ("weights", "id", "censoring", "time_varying", "treatment", "replicates")
        if k in kw
    }
    cols.setdefault("treatment", "A")
    outcome = {c: [f"{c}{t}" for t in range(1, visits + 1)] for c in causes}
    baseline = kw.pop("baseline", ["W"])
    if "replicates" in cols:
        data = L.LongitudinalData.from_frame(d, outcome=outcome, baseline=["W"], **cols)
        return method(plans, **(opts | kw)).fit(data)
    return method(plans, **(opts | kw)).fit(d, outcome=outcome, baseline=baseline, **cols)


def names(plan="rule", h=2, causes="PQ"):
    head = "ate" if " vs " in plan else "cif"
    return [f"{head}_regimen[{plan}, {c} @ t={h}]" for c in causes]


def total(r, plan="rule", h=2, causes="PQ"):
    return r.contrast(np.sum, names(plan, h, causes), scale="level", gradient=np.ones_like)


def withheld(e):
    assert not e.supplies_inference
    assert e.inference == "constant_node_plugin"
    assert np.isfinite(e.plugin_std_error)
    with pytest.raises(CapabilityError):
        _ = e.ci


@pytest.mark.parametrize("hazard", [False, True])
@pytest.mark.parametrize("causes", ["PQ", "QP"])
def test_t1_saturated(hazard, causes):
    d = panel()
    r = fit(
        d,
        hazard=hazard,
        causes=causes,
        outcome_learner=CellMeans(),
        **({"competing_learner": CellMeans()} if hazard else {"pseudo_learner": CellMeans()}),
    )
    for plan, p in [("rule", 1.0), ("ctl", 0.7), ("rule vs ctl", 0.3)]:
        e = total(r, plan)
        # Enumerate first failures directly from the raw panel, by treatment plan.
        for label, matches in [("rule", d.W == d.A), ("ctl", d.A == 0)]:
            if label not in plan:
                continue
            paths = {v.path for v in e._incidence if v.path.label == label}
            assert len(paths) == 1
            (path,) = paths
            first = set()
            survivors = 0
            for row in d[matches].to_dict("records"):
                failure = next(((c, t) for t in (1, 2) for c in "PQ" if row[c + str(t)]), None)
                if failure is None:
                    survivors += 1
                else:
                    first.add(failure)
            assert set(path.seen) == first
            assert path.survivor == bool(survivors)
            assert path.full == (survivors == 0)
        if hazard:
            assert not r.converged
        else:
            assert e.psi == pytest.approx(p, abs=1e-12)
        for c, key in zip("PQ", names(plan), strict=True):
            level = r.estimates[key]
            y = d[c + "2"].to_numpy()
            # At a clipped hazard use the attained conditional predictions.
            m = r.estimates[names(causes=c)[0]].psi if hazard else 0.5
            ref = r.estimates[names("ctl", causes=c)[0]].psi if hazard else 0.35
            mu = np.where(d.W == 0, m, 2 * ref - m)
            target = 2 * (d.W == d.A) * (y - m)
            ctl = mu - ref + 2 * (d.A == 0) * (y - mu)
            expected = {"rule": target, "ctl": ctl, "rule vs ctl": target - ctl}[plan]
            np.testing.assert_allclose(level.influence_curve, expected, atol=1e-12)
            assert [(v.path.label, v.cause, v.horizon, v.value) for v in level._incidence] == [
                (lab, c, 2, 1 if j == 0 else -1) for j, lab in enumerate(plan.split(" vs "))
            ]
    if not hazard:
        assert r.rmst("rule", 3).psi == pytest.approx(1.5)
    withheld(total(r))


def survivor(d):
    d.loc[d.index[len(d) // 4 - 1], ["P2", "Q2"]] = 0
    return d


@pytest.mark.parametrize("weight", [0.0, 1.0])
@pytest.mark.parametrize("folds", [1, 5])
def test_t2_survivor(weight, folds):
    d = survivor(panel(150))
    d.loc[149, ["cl", "wt"]] = [50, weight]
    r = fit(d, weights="wt", id="cl", n_folds=folds)
    assert bool(total(r).supplies_inference) == bool(weight)
    assert bool(r.estimates[names()[0]]._incidence) == (weight == 0)


def test_t2_mask():
    from types import SimpleNamespace

    from cleverly.inference._incidence import Leaf, Path, withhold

    # Five distinct exclusions. The two cause fits see disjoint terminal failures.
    ones = np.ones(7, int)
    data = SimpleNamespace(
        weights=ones * (np.arange(7) != 2),
        cause_labels=("P", "Q", "R"),
        uncensored_through=lambda t: np.arange(7) != 3,
        event_by=lambda t, c=None: (
            (np.arange(7) == 4)
            if t == 1
            else np.isin(np.arange(7), {"P": [5], "R": [4], "Q": [6], None: [4, 5, 6]}[c])
        ),
    )
    nodes = [
        SimpleNamespace(
            time=2, trained_on=~np.isin(np.arange(7), [0, j]), clever=ones * (np.arange(7) != 1)
        )
        for j in [5, 6]
    ]
    path, _ = E._incidence_path(data, "x", 2, nodes)
    assert path.full and set(path.seen) == {("P", 2), ("Q", 2)}
    assert not E._incidence_path(data, "x", 2, [])[0].full
    assert not Path("x", 2, (), False, False).full
    assert withhold(tuple(Leaf(path, c, 2, 1) for c in "PQ"), False)


def test_t3_combinations():
    r = fit(panel(150))
    n = names()
    for f, keys, kw in [
        (np.sum, n[::-1], {}),
        (np.sum, n, {"scale": "ratio"}),
        (np.sum, n, {"transform": Transform.log()}),
        (lambda x: 1 - x.sum(), n, {}),
        (lambda x: np.log(x.sum()), n, {}),
        (lambda x: 1e12 + x.sum(), n, {}),
        (lambda x: 1e12 + x.sum(), n, {"gradient": np.ones_like}),
        (lambda x: (x.sum() - 1) ** 2, n, {"gradient": np.zeros_like}),
        (lambda x: x[0] + 0.9 * x[1], n, {}),
        (np.sum, names("rule vs ctl") + names("ctl"), {}),
        (lambda x: x[:2].sum() - 0.9 * x[2:].sum(), n + names("ctl"), {}),
    ]:
        withheld(r.contrast(f, keys, **kw))
    assert total(r, h=1).supplies_inference
    assert r.contrast(lambda x: x[:2].sum() - x[2:].sum(), n + names(h=1)).supplies_inference
    assert r.rmst("rule", 3).supplies_inference
    assert total(r, "rule vs ctl").supplies_inference


@pytest.mark.parametrize("spacing", [0.999998, 0.9999995])
def test_t3_grid(spacing):
    d = panel(150)
    for c in "PQ":
        d[c + "3"] = d[c + "2"]
    source = fit(d, visits=3, horizons=[1, 2])
    tau = 2.0 + spacing
    data = replace(source.data, time_grid=(1.0, 1.0 + spacing, tau))
    est = source.estimator
    est.horizons = [1.0, 1.0 + spacing]
    for times in [(), (tau,)]:
        est.restricted_horizons = times
        result = est.fit(data)
        for view in [result, loads(dumps(result))]:
            e = view.rmst("rule", tau)
            assert e._incidence
            assert e.supplies_inference == (spacing >= 0.999999)


def test_t3_span():
    from cleverly.inference._incidence import Leaf, Path, withhold

    p = Path("rule", 2, tuple(product("PQ", [1, 2])), False, True)
    for scale, spacing in product((1e-9, 1.0, 1e9), (0.999998, 0.9999995)):
        leaves = tuple(Leaf(p, c, h, scale * b) for c in "PQ" for h, b in [(1, spacing), (2, 1)])
        assert withhold(leaves, False) == (spacing < 0.999999)
    t = tuple(Leaf(p, c, 2, 1.0) for c in "PQ")
    ctrl = replace(p, label="ctl", survivor=True, full=False)
    half = tuple(Leaf(ctrl, c, 2, -0.5) for c in "PQ")
    assert not withhold(
        t + half + tuple(replace(l, path=replace(ctrl, label="other")) for l in half), False
    )
    assert withhold(t + half + tuple(replace(l, value=0.5) for l in half), False)
    assert not withhold(t + tuple(replace(l, value=-1 + 1e-8) for l in t), False)


@pytest.mark.parametrize("visits", [1, 2])
def test_t4_stored_and_replayed(visits):
    r = fit(
        panel(150, visits=visits), visits=visits, restricted_horizons=(visits + 1,), n_bootstrap=40
    )
    for result in [r, loads(dumps(r))]:
        withheld(total(result, h=visits))
        e = result.rmst("rule", visits + 1)
        assert e._incidence
        assert e.supplies_inference == (visits == 2)
        for bound in (result.config.g_bounds, (0.1, 0.9)):
            replay = E._refit_bound(result, result.repeats[0], bound)
            assert replay.estimates[e.name]._incidence
            assert replay.estimates[e.name].inference == e.inference


def one_hot(h):
    return (rule(h)[:, None] == np.arange(2)).astype(float)


@pytest.mark.parametrize(
    "mode", ["sdr", "policy", "positive", "later", "ipsi", "ipw", "gcomp", "simulation", "split"]
)
def test_t5_paths(mode):
    d = panel(150)
    kw = {}
    if mode == "sdr":
        kw.update(method=L.SDR)
    if mode in ("policy", "positive"):
        policy = one_hot if mode == "policy" else lambda h: np.full((len(rule(h)), 2), 0.5)
        kw.update(plans={"rule": Stochastic(policy, "rule", density_kind="known"), "ctl": 0})
    if mode == "later":
        d["L"] = np.where(d.P1 + d.Q1, np.nan, np.random.default_rng(408019).normal(size=len(d)))
        kw.update(time_varying=[[], ["L"]])
    if mode == "ipsi":
        d.loc[(d.P2 + d.Q2) == 0, "Q2"] = 1
        d["B"] = np.where(
            d.P1 + d.Q1, np.nan, np.random.default_rng(408010).integers(2, size=len(d))
        )
        kw.update(
            method=L.IPSI,
            plans={"rule": Incremental(2.0), "ctl": Incremental(1.0)},
            treatment=["A", "B"],
            time_varying=[[], []],
        )
    if mode in ("ipw", "gcomp", "simulation"):
        cls = {
            "ipw": L.SequentialIPW,
            "gcomp": L.SequentialGComputation,
            "simulation": L.ParametricGFormula,
        }[mode]
        opts = {"reference": "ctl", "horizons": [1, 2], "random_state": 408004}
        if mode != "simulation":
            opts.update(n_folds=1)
            if mode == "ipw":
                opts.update(treatment_learner=LogisticRegression(random_state=408003))
            else:
                opts.update(
                    outcome_learner=LogisticRegression(random_state=408002),
                    pseudo_learner=LinearRegression(),
                )
        r = cls(PLANS, **opts).fit(
            d, outcome={"P": ["P1", "P2"], "Q": ["Q1", "Q2"]}, treatment="A", baseline=["W"]
        )
    else:
        if mode == "split":
            d = panel(150, static=True)
            kw.update(
                hazard=True,
                plans={**STATIC, "split": L.Separable(arms={"P": 1, "Q": 0}, first="P")},
                targeting="one_step",
            )
        r = fit(d, **kw)
    if mode == "split":
        assert not r.estimates[names("split")[0]]._incidence
    if mode in ("positive", "simulation"):
        assert not r.estimates[names()[0]]._incidence
    elif mode in ("ipw", "gcomp"):
        assert not total(r).supplies_inference
    elif mode != "split":
        withheld(total(r))


def design(p, h, x):
    return np.column_stack([np.ones(len(x)), np.full(len(x), 7.0 * (p == "rule"))])


@pytest.mark.parametrize("link", ["identity", "log", "logit"])
def test_t6_projection(link):
    m = MSM(design=design, terms=("base", "effect"), design_kind="known", link=link)
    r = fit(panel(150), msm=m, horizons=[2], reference=None, causes="QP")
    keys = [f"msm_regimen[{term}, {c}]" for c in "PQ" for term in ("base", "effect")]
    g = {"identity": lambda z: z, "log": np.exp, "logit": lambda z: 1 / (1 + np.exp(-z))}[link]

    def f(x):
        return g(x[0] + 7 * x[1]) + g(x[2] + 7 * x[3])

    withheld(r.contrast(f, keys))
    assert r.contrast(lambda x: f(x) - g(x[0]) - g(x[2]), keys).supplies_inference
    for key in keys:
        e = r.estimates[key]
        for lab, v in [("rule", 0.5), ("ctl", 0.35)]:
            b = sum(l.value for l in e._incidence if l.path.label == lab)
            deriv = {"identity": 1, "log": v, "logit": v * (1 - v)}[link]
            expected = float(lab == "ctl") if "base" in key else (1 if lab == "rule" else -1) / 7
            assert b * deriv == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("visits,causes", [(1, "PQ"), (2, "PQ"), (3, "PQR")])
def test_t7_paid(visits, causes):
    r = fit(
        panel(150, static=True, visits=visits, causes=causes),
        hazard=True,
        plans=STATIC,
        visits=visits,
        causes=causes,
    )
    n = names(h=visits, causes=causes)
    assert all(r.estimates[k]._incidence[0].path.supplemented for k in n)
    assert total(r, h=visits, causes=causes).supplies_inference
    stripped = replace(r, estimates={k: replace(e, node=None) for k, e in r.estimates.items()})
    withheld(total(stripped, h=visits, causes=causes))


@pytest.mark.parametrize(
    "mode",
    [
        "linearized",
        "refit",
        "jackknife",
        "folds",
        "repeats",
        "tiny",
        "absent",
        "late",
        "partial",
        "both",
    ],
)
def test_t7_variance(mode):
    d = panel(150, static=True)
    kw = {"weights": "wt", "plans": STATIC, "hazard": True}
    if mode in ("linearized", "refit"):
        columns = tuple(f"jk{i}" for i in range(10))
        for i, col in enumerate(columns):
            d[col] = np.where(d.index % 10 == i, 0.0, 10 / 9)
        kw.update(replicates=ReplicateDesign(columns=columns, type="JK1"), replicate_variance=mode)
    elif mode == "jackknife":
        d.cl = d.index % 10
        kw.update(id="cl", cluster_variance="jackknife")
    elif mode in ("folds", "repeats"):
        kw.update(n_folds=5, repeats=2 if mode == "repeats" else 1)
    elif mode == "tiny":
        d.loc[(d.A == 1) & (d.P1 + d.Q1 == 0), "wt"] = 1e-9
    elif mode == "absent":
        d["R1"] = d["R2"] = 0
        kw.update(causes="PQR")
    elif mode == "late":
        rows = (d.A == 1) & (d.P1 + d.Q1 == 0)
        d.loc[rows, ["P2", "Q2"]] = [0, 1]
    elif mode in ("partial", "both"):
        d = panel(150)
        d.loc[(d.W == 0) & (d.A == 1) & (d.P2 + d.Q2 == 0), "P2"] = 1
        if mode == "both":
            d.loc[d.P2 + d.Q2 == 0, "Q2"] = 1
        kw.update(plans={**PLANS, "all": 1})
    r = fit(d, **kw)
    if mode in ("partial", "both", "repeats"):
        withheld(total(r))
        if mode == "both":
            withheld(r.contrast(np.sum, names() + names("all", 1)))
    else:
        assert r.estimates[names()[0]]._incidence[0].path.supplemented
        if mode in ("linearized", "refit"):
            e = total(r)
            assert e.replicate.df == 9
            if mode == "refit":
                np.testing.assert_array_equal(
                    e.replicate.gradient, sum(r.estimates[n].replicate.gradient for n in names())
                )
            else:
                assert e.replicate.gradient is None
        if mode == "jackknife":
            e = total(r)
            assert e.inference == "unmeasured_estimand_plugin" and e.supplies_inference
            assert e.reference_df == 8
            np.testing.assert_array_equal(
                e.jackknife.gradient, sum(r.estimates[n].jackknife.gradient for n in names())
            )
        elif mode == "absent":
            assert not total(r, causes=kw.get("causes", "PQ")).supplies_inference
        else:
            assert total(r).supplies_inference


def test_t2_first_event_and_censoring():
    d = survivor(panel(150))
    d["C1"] = d["C2"] = 1
    d.loc[149, "C2"] = 0
    d.loc[149, ["P2", "Q2"]] = np.nan
    r = fit(d, censoring=["C1", "C2"])
    withheld(total(r))
    d = panel(150)
    d["P1"] = d.P1 + d.Q1
    d["P2"] = d.P2 + d.Q2
    d["Q1"] = d["Q2"] = 0
    assert not fit(d, causes="P").estimates[names()[0]]._incidence
    r = fit(d)
    assert not total(r).supplies_inference
    assert set(r.estimates[names()[0]]._incidence[0].path.seen) == {("P", 1), ("P", 2)}


@pytest.mark.parametrize("kind", ["extra", "vary", "time", "rows", "repeat", "duplicate", "zero"])
def test_t6_rows(kind):
    def matrix(p, h, x):
        a, b = design(p, h, x).T
        v = np.asarray(x["W"])
        extra = {"extra": [v], "time": [a * (h == 2)], "duplicate": [2 * b], "zero": [0 * b]}.get(
            kind, []
        )
        return np.column_stack([a, b + v if kind == "vary" else b, *extra])

    def weights(p, h, x):
        return np.full(len(x), 1.0 + (p == "rule")) + (
            np.asarray(x["W"]) if kind == "rows" else 0.0
        )

    terms = (
        ("base", "effect", "third")
        if kind in ("extra", "time", "duplicate", "zero")
        else ("base", "effect")
    )
    m = MSM(design=matrix, terms=terms, design_kind="known", weights=weights, weights_kind="known")
    d = panel(150)
    d.wt = np.linspace(0.2, 3, len(d))
    opts = {
        "msm": m,
        "reference": None,
        "horizons": [1, 2] if kind == "time" else [2],
        "weights": "wt",
        "id": "cl",
    }
    if kind in ("duplicate", "zero"):
        with pytest.raises(ValueError):
            fit(d, **opts)
        return
    if kind == "repeat":
        opts.update(repeats=2, n_folds=5)
    r = fit(d, **opts)
    for draw in r._repeats:
        for mf in draw.msm_fits:
            loads = E._incidence_loadings(mf, r.data.weights)
            raw = np.stack([f.steps[0].value for f in mf.fits], 1)
            np.testing.assert_allclose(np.einsum("ick,ic->k", loads, raw), mf.beta, atol=1e-10)
            marginal = np.array([f.psi_scaled for f in mf.fits]) @ loads.sum(axis=0)
            if kind in ("time", "repeat"):
                np.testing.assert_allclose(marginal, mf.beta, atol=1e-10)
            for k, term in enumerate(terms):
                e = draw.estimates[f"msm_regimen[{term}, {mf.cause}]"]
                for i, f in enumerate(mf.fits):
                    parts = [
                        v.value
                        for v in e._incidence
                        if v.path.label == f.regimen.label and v.horizon == f.horizon
                    ]
                    assert sum(parts) == pytest.approx(loads[:, i, k].sum())
                    assert sum(map(abs, parts)) == pytest.approx(abs(loads[:, i, k]).sum())
    if kind == "extra":
        assert r.contrast(
            lambda x: x[0] - x[1], [f"msm_regimen[third, {c}]" for c in "PQ"]
        ).supplies_inference


def test_t4_consumers():
    from cleverly.exceptions import RefusalReason
    from cleverly.plotting import forest

    r = fit(
        panel(150, visits=1), visits=1, restricted_horizons=(2,), n_bootstrap=40, simultaneous=True
    )
    e = r.rmst("rule", 2)
    withheld(e)
    assert e.bootstrap.withheld and e.bootstrap.diagnostic
    for call in [lambda: e.std_error, lambda: e.pvalue, e.wald_test]:
        with pytest.raises(CapabilityError) as err:
            call()
        assert err.value.refusal.reason == RefusalReason.INFERENCE_GAP
    assert e.name not in r.simultaneous.bands and set(names(h=1)) <= set(r.simultaneous.bands)
    table = r.to_frame().set_index("estimand")
    assert np.isnan(
        table.loc[e.name, ["std_err", "ci_lower", "ci_upper", "p_value"]].astype(float)
    ).all()
    assert table.loc[e.name, "plugin_std_err"] == e.plugin_std_error
    import json

    assert json.loads(table.loc[e.name, "caution_counts"]) == e.to_dict()["caution_counts"]
    assert table.loc[e.name, "inference"] == e.inference
    assert np.isfinite(table.loc[e.name, "bootstrap_sd"])
    row = r.incidence_total().set_index("regimen").loc["rule"]
    assert np.isnan(row.std_err) and row.plugin_std_err == e.plugin_std_error
    assert row.inference == e.inference
    assert r.summary() and r.validate().items and r.assess(random_state=408004).diagnostics.items
    assert forest(e).axes and r.plot(cause="P").axes
    for lab in ("rule", "ctl"):
        with pytest.raises(ValueError):
            r.sensitivity.evalue(r.rmst(lab, 2).name)
    keys = [r.rmtl("rule", 2, c).name for c in "PQ"]
    withheld(r.contrast(np.sum, keys))
    np.testing.assert_array_equal(r.covariance(keys), r.covariance(names(h=1)))
    assert r.rmst("ctl", 2).supplies_inference


def test_t4_refits_and_isotonic(monkeypatch):
    r = fit(panel(150))
    s = fit(survivor(panel(150)))
    assert total(r.estimator.refit(s.data, random_state=408004)).supplies_inference
    withheld(total(s.estimator.refit(r.data, random_state=408004)))
    project = E._project_fits

    def forced(fits):
        return project(
            {
                k: replace(f, psi_scaled=0.7) if f.horizon == 1 and f.regimen.label == "rule" else f
                for k, f in fits.items()
            }
        )

    monkeypatch.setattr(E, "_project_fits", forced)
    moved = fit(panel(150), isotonic=True)
    assert moved.isotonic_moves
    withheld(total(moved))


def test_t2_mixed_repeats():
    r = fit(panel(150), repeats=3, n_folds=5)
    s = fit(survivor(panel(150)), repeats=3, n_folds=5)
    assert total(s).supplies_inference
    assert all(draw.estimates[names()[0]]._incidence for draw in r._repeats)
    mixed = replace(s, _repeats=(*s._repeats[:2], r._repeats[-1]))
    withheld(total(mixed))
    assert not total(mixed)._incidence


def test_t3_filtered():
    from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast

    d = panel(150)
    d.loc[d.P2 + d.Q2 == 0, "Q2"] = 1
    study = CausalStudy(
        d,
        design=LongitudinalTreatment(
            outcome={"P": ["P1", "P2"], "Q": ["Q1", "Q2"]}, treatment="A", baseline=["W"]
        ),
    )
    r = study.estimate(
        RegimeContrast(PLANS, reference="ctl", horizons=[1, 2]),
        n_folds=5,
        random_state=408004,
        treatment_learner=LogisticRegression(random_state=408003),
        outcome_learner=LogisticRegression(random_state=408002),
        pseudo_learner=LinearRegression(),
    )
    for result in (r, loads(dumps(r))):
        assert names()[0] not in result.estimates
        withheld(total(result, "rule vs ctl"))
        assert len(result.estimates[names("rule vs ctl")[0]]._incidence) == 2


def test_t3_one_control_survivor():
    d = panel(150)
    d.loc[d.P2 + d.Q2 == 0, "Q2"] = 1
    d.loc[449, "Q2"] = 0
    r = fit(d)
    assert total(r, "rule vs ctl").supplies_inference
    withheld(total(r))


@pytest.mark.parametrize("defect", ["mass", "row", "loading", "gradient", "node", "survivor"])
def test_t7_coverage(monkeypatch, defect):
    original = E._with_incidence
    cells = E.boundary_cells

    def broken(data, report, models):
        key = names()[0]
        e = report.estimates[key]
        f = report.contributors[key][0]
        node = e.node
        index = node.loadings.levels.index(key)
        if defect == "loading":
            loads = node.loadings.loadings.copy()
            loads[:, index, :] = 0
            node = replace(node, loadings=replace(node.loadings, loadings=loads))
        if defect == "gradient":
            grad = node.gradient.copy()
            grad[index] = 0.5
            node = replace(node, gradient=grad)
        if defect == "node":
            node = None
        if defect in ("mass", "row", "survivor"):

            def changed(fit):
                for cell in cells(fit):
                    if fit is f and cell.time == 2:
                        rows = cell.rows.copy()
                        if defect == "row":
                            rows[np.flatnonzero(rows)[0]] = False
                        if defect == "survivor":
                            rows[np.flatnonzero(data.event_by(2) == 0)[0]] = True
                        cell = cell._replace(
                            rows=rows, mass=None if defect == "mass" else cell.mass
                        )
                    yield cell

            monkeypatch.setattr(E, "boundary_cells", changed)
        damaged = replace(report, estimates={**report.estimates, key: replace(e, node=node)})
        out = original(data, damaged, models)
        # Isolate the classification from the variance of the input.
        return replace(
            out, estimates={**out.estimates, key: replace(out.estimates[key], node=e.node)}
        )

    monkeypatch.setattr(E, "_with_incidence", broken)
    r = fit(panel(150, static=True), plans=STATIC, hazard=True)
    withheld(total(r))


@pytest.mark.parametrize("hazard", [False, True])
@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_t4_options(weight, hazard):
    d = survivor(panel(150, static=hazard))
    d.loc[149, "wt"] = weight
    d["C1"] = d["C2"] = 1
    d.loc[148, "C2"] = 0
    d.loc[148, ["P2", "Q2"]] = np.nan
    d["Z"] = d.index % 3
    r = fit(
        d,
        hazard=hazard,
        plans=STATIC if hazard else PLANS,
        censoring=["C1", "C2"],
        id="cl",
        weights="wt",
        baseline=["W", "Z"],
        n_bootstrap=40,
    )
    for result in (r, loads(dumps(r))):
        for view in (
            result,
            *(
                replace(
                    result, estimates=E._refit_bound(result, result.repeats[0], bound).estimates
                )
                for bound in [result.config.g_bounds, (0.1, 0.9)]
            ),
        ):
            e = total(view)
            assert bool(e._incidence) == (weight == 0)
            if not weight:
                assert e._incidence[0].path.supplemented == hazard
            assert e.supplies_inference == bool(weight or hazard)


def test_t5_saturated_terms():
    def saturated(p, h, x):
        k = 2 * (p == "rule") + h - 1
        return np.tile(np.eye(4)[k], (len(x), 1))

    m = MSM(design=saturated, terms=("ctl1", "ctl2", "early", "last"), design_kind="known")
    r = fit(panel(150), msm=m, reference=None, causes="QP")
    for term in m.terms:
        keys = [f"msm_regimen[{term}, {c}]" for c in "PQ"]
        e = r.contrast(np.sum, keys)
        if term == "last":
            withheld(e)
        else:
            assert e.supplies_inference
        assert r.contrast(lambda x: x[0] - x[1], keys).supplies_inference


def test_t3_reported_scale_and_zero_guard():
    from cleverly.inference.results import transform_estimate

    r = fit(panel(150))
    e = total(r)
    assert transform_estimate(e, Transform.log())._incidence == e._incidence
    assert r.contrast(lambda x: 1e12 + x.sum(), names(h=1)).supplies_inference
    for a in (1e-9, 1.0, 1e9):
        withheld(r.contrast(lambda x, a=a: a * x.sum(), names()))
    for b in (1e-9, 1e-5):
        for other in (names(h=1), names("ctl")):
            withheld(r.contrast(lambda x, b=b: x[:2].sum() + b * x[2:].sum(), names() + other))


def test_t2_unreported_visit_and_empty_terminal():
    d = panel(150)
    r = fit(d, horizons=[2])
    assert set(total(r)._incidence[0].path.seen) == set(product("PQ", [1, 2]))
    d["P1"], d["Q1"] = d.P2, d.Q2
    with pytest.raises(LongitudinalError):
        fit(d)


def test_t4_resample_only():
    d = survivor(panel(150))
    r = fit(d, n_bootstrap=40)
    assert not total(r)._incidence and total(r).supplies_inference
    assert total(r).bootstrap is not None
    d.loc[149, "Q2"] = 1
    full = fit(d)
    withheld(r.estimator.refit(full.data, random_state=408004).contrast(np.sum, names()))


def test_t7_nested_variance_copy():
    r = fit(panel(150, static=True), plans=STATIC, hazard=True)
    first, second = names()
    estimates = dict(r.estimates)
    estimates[first] = replace(estimates[first], node=None)
    damaged = replace(r, estimates=estimates)
    nested = damaged.contrast(lambda x: x[0], [first], gradient=np.ones_like, scale="level")
    assert nested.supplies_inference and not nested._incidence[0].path.supplemented
    # Reusing this stored input beside a covered cause still lacks the first loading.
    estimates[first] = replace(nested, name=first)
    again = replace(r, estimates=estimates)
    withheld(total(again))
    # A cancelled input needs no loading.
    assert again.contrast(
        lambda x: x[1], [first, second], gradient=lambda x: np.array([0.0, 1.0])
    ).supplies_inference


def test_t7_signed_gradient():
    r = fit(panel(150, static=True), plans=STATIC, hazard=True)
    n = names("rule vs ctl")
    e = r.contrast(np.sum, n, gradient=np.ones_like)
    assert e.supplies_inference
    np.testing.assert_array_equal(e.node.gradient, sum(r.estimates[k].node.gradient for k in n))
    on = r.incidence_total()
    stripped = replace(r, estimates={k: replace(v, _incidence=()) for k, v in r.estimates.items()})
    pd.testing.assert_frame_equal(on, stripped.incidence_total(), check_exact=True)


def test_t6_truncated_direction():
    from types import SimpleNamespace

    d = np.eye(2)[None, :, :]
    weights = np.array([[1.0, 1e-16]])
    model = SimpleNamespace(design=d, weights=weights, link="identity")
    fit = SimpleNamespace(model=model, projection=SimpleNamespace(jacobian=np.diag(weights[0])))
    np.testing.assert_allclose(E._incidence_loadings(fit, np.ones(1)), d)


def test_t4_numerical_bytes():
    for hazard in (True, False):
        r = fit(panel(150), hazard=hazard)
        off = replace(r, estimates={k: replace(v, _incidence=()) for k, v in r.estimates.items()})
        for plan in ("rule", "ctl", "rule vs ctl"):
            a, b = total(r, plan), total(off, plan)
            assert a.influence_curve.tobytes() == b.influence_curve.tobytes()
            for field in (
                "psi",
                "variance",
                "plugin_std_error",
                "acceleration",
                "small_sample_df",
                "reference_df",
                "deciding_df",
                "design_df",
            ):
                assert getattr(a, field) == getattr(b, field)
            if plan == "rule":
                withheld(a)
                assert b.supplies_inference
            else:
                assert a.inference == b.inference and a.support == b.support


def test_t3_zero_only_on_selected_terminal():
    from cleverly.inference._incidence import Leaf, Path, withhold

    p = Path("rule", 2, (("P", 1), ("Q", 2)), False, True)
    leaves = tuple(Leaf(p, c, 2, 0.0) for c in "PQ")
    assert withhold(leaves, True)
    assert not withhold(leaves[:1], True)
    assert not withhold(leaves, False)
    assert not withhold(tuple(replace(l, path=replace(p, supplemented=True)) for l in leaves), True)
