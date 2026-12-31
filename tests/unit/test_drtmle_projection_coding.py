"""Coding and limits of the guarded difference projection."""

from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from cleverly.bases import Modifiers, UserBasis
from cleverly.effect_modification import EffectModification, orthonormal_terms
from cleverly.estimators import DRTMLE
from cleverly.estimators.reduced import fit_reduced
from cleverly.validation import score_check
from tests.unit.test_drtmle_projection_once import curve, fluct, point, se


def score_sample(seed):
    n = 1000
    rng = np.random.default_rng([seed, n])
    age = rng.normal(50, 10, n)
    sex = rng.binomial(1, 0.5, n) * 1.0
    w = rng.normal(size=n)
    rng.integers(0, 3, n)  # site
    p = expit(0.04 * (age - 50) + 0.5 * w)
    a = (rng.random(n) < p) * 1.0
    z = (age - 50) / 10
    eta = -0.4 + 0.4 * z + 0.5 * sex + 0.8 * w + 0.6 * z * w + a * (0.4 + 0.5 * z - 0.4 * sex)
    y = 20 + 5 * eta + rng.normal(0, 5, n)
    return pd.DataFrame({"Y": y, "A": a, "age": age, "sex": sex, "W": w, "p": p})


def design(x, origin, unit, product):
    v = origin + unit * ((x["age"] - 50) / 10)
    u = x["sex"]
    y = np.column_stack((np.ones(len(v)), v, u))
    if not product:
        return y
    z = np.column_stack((y, v * u))
    return z[:, [0, 3, 1, 2]] if product == "first" else z


def fit(frame, kind="tree", origin=0, unit=1, *, known=True, product=False, inputs=None, **opts):
    learner = DecisionTreeRegressor(min_samples_leaf=40, random_state=0)
    if kind == "hgb":
        learner = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=0,
        )
    if kind == "monotone":
        learner.set_params(monotonic_cst=[1])
    terms = ("constant", "v", "sex") + (("interaction",) if product else ())
    if product == "first":
        terms = ("constant", "interaction", "v", "sex")
    basis = UserBasis(
        partial(design, origin=origin, unit=unit, product=product), terms, ("age", "sex"), "known"
    )
    params = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=500),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
        "reduced_outcome_learner": learner,
        "reduced_treatment_learner": LogisticRegression(),
        "reduced_mechanism_residual_learner": learner,
        "effect_modification": EffectModification(
            basis, Modifiers(["age", "sex"]), "difference", treatment=1, reference=0
        ),
    }
    data = {"treatment_probabilities": frame.p.to_numpy() if known else None}
    return (
        DRTMLE(**(params | opts))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["age", "sex", "W"],
            **(data | (inputs or {})),
        )
        .single()
    )


@pytest.mark.parametrize("kind,seed", [("hgb", 9), ("tree", 5)])
def test_witness(kind, seed):
    f = score_sample(seed)
    a, b = [list(fit(f, kind, h, u).estimates.values())[1] for h, u in [(0, 1), (98.2, 0.9)]]
    assert abs(a.psi - 0.9 * b.psi) < 1e-6 * a.plugin_std_error


@pytest.mark.parametrize("n", [600, 6000, 60000])
@pytest.mark.parametrize("sorted_levels", [False, True])
def test_transform(n, sorted_levels):
    rng = np.random.default_rng(1)
    i = np.arange(n)
    u = i * 3 // n if sorted_levels else i % 3
    x = np.column_stack((u == 1, u == 2, np.ones(n)))
    w = rng.exponential(size=n)
    w[rng.random(n) < 0.1] = 0
    z, _ = orthonormal_terms(x, w)
    np.testing.assert_allclose(z.T @ (w[:, None] * z) / w.sum(), np.eye(3), atol=1e-12, rtol=0)
    np.testing.assert_allclose(z[:, 0], 1, atol=1e-12, rtol=0)
    assert (z[u == 1, 1] > 0).all() and (z[u == 2, 2] > 0).all()
    idx = rng.permutation(n)
    for h in (2, 50, 300):
        y = x @ np.array([[7.0, 0.2, 0], [0, 1.0, 0], [h, 1.0, 1.0]])
        np.testing.assert_allclose(orthonormal_terms(y[idx], w[idx])[0], z[idx], atol=1e-10, rtol=0)


def test_near_copy():
    v = np.random.default_rng(1).normal(size=600)
    x = np.column_stack((np.ones(600), v, v + 3e-5 * np.sin(np.arange(600))))
    w = np.ones(600)
    for h in (100, 300):
        np.testing.assert_allclose(
            orthonormal_terms(x + np.array([0, h, h]), w)[0],
            orthonormal_terms(x, w)[0],
            rtol=0,
            atol=1e-6,
        )


def same_fit(a, b, h, u):
    transform = np.eye(len(a.estimates))
    transform[0, 1] = h
    transform[1, 1] = u
    if len(transform) == 4:
        transform[2, 3] = h
        transform[3, 3] = u
    for r in (a, b):
        assert fluct(r).converged and fluct(r).reduction.exit_reason == "tolerance"
        scores = score_check(r)
        assert max(row.ratio for row in scores.rows if row.kind != "diagnostic") < 0.1
        assert scores.passed and r.diagnostics.corrections().passed
    for e, d, row in zip(a.estimates.values(), b.estimates.values(), transform, strict=True):
        assert (e.inference, e.support.label, e.supplies_inference) == (
            d.inference,
            d.support.label,
            d.supplies_inference,
        )
        mapped = b.contrast(
            lambda v, row=row: row @ v, list(b.estimates), gradient=lambda v, row=row: row
        )
        tol = 1e-6 * e.plugin_std_error
        assert abs(e.psi - mapped.psi) < tol
        assert abs(e.plugin_std_error - mapped.plugin_std_error) < tol
        if e.supplies_inference:
            assert abs(e.std_error - mapped.std_error) < tol
            np.testing.assert_allclose(e.ci, mapped.ci, rtol=0, atol=tol)


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("kind,seed", [("tree", 5), ("hgb", 9), ("monotone", 5)])
def test_coding(kind, seed, known):
    f = score_sample(seed)
    a = fit(f, kind, known=known)
    units = [(140, 4), (98.2, 0.9), (0, 0.001), (0, 1000)]
    if kind != "monotone":
        units.append((0, -1))
    for h, u in units:
        same_fit(a, fit(f, kind, h, u, known=known), h, u)


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("crossfit", ["pooled", "foldwise"])
@pytest.mark.parametrize("kind", ["tree", "hgb"])
def test_product(known, crossfit, kind):
    f = score_sample(5)
    opts = {
        "product": True,
        "kind": kind,
        "cross_fit": True,
        "n_folds": 5,
        "q_bounds": (-100, 100),
        "reduced_crossfit": crossfit,
        "known": known,
    }
    same_fit(fit(f, **opts), fit(f, origin=5, **opts), 5, 1)


@pytest.mark.parametrize("cross", ["in_sample", "pooled", "foldwise"])
@pytest.mark.parametrize("weighted", [False, True])
def test_hand_computed(cross, weighted):
    """The predictions and the point, with the terms from a Gram-Schmidt pass written here."""
    f = score_sample(5)
    w = np.ones(len(f))
    if weighted:
        w = np.where(f.W > 0, 1.0, 2.5)
        w[::13] = 0
        f["wt"] = w
    opts = {"inputs": {"weights": "wt", "mechanism_law": "target"} if weighted else None}
    if cross != "in_sample":
        opts |= {"cross_fit": True, "n_folds": 4, "q_bounds": (-100, 100)}
        opts["reduced_crossfit"] = cross
    r = fit(f, origin=140, unit=4, product=True, **opts)
    x = design(f, 140, 4, True)
    share = w / w.sum()
    z = []
    for column in x.T:
        for _ in range(2):
            for done in z:
                column = column - (share @ (column * done)) * done
        z.append(column / np.sqrt(share @ column**2))
    z = np.column_stack(z)
    back = (z * share[:, None]).T @ x
    a = f.A.to_numpy()
    g = np.column_stack((1 - f.p, f.p))
    y = r.nuisance.scaler.scale(f.Y.to_numpy())
    qr = np.empty((len(f), 2, 4))
    every = np.arange(len(f))
    folds = [(every, every)] if cross == "in_sample" else list(r.nuisance.folds)
    for k, (train, test) in enumerate(folds):
        q = fluct(r).targeted if cross != "foldwise" else fluct(r).carried[k]
        for j in (0, 1):
            # A foldwise slab is stored at the observed arm, which is all that arm j trains on.
            residual = y - np.asarray(q.observed)
            rows = train[(a[train] == j) & (w[train] > 0)]
            sites = np.unique(g[rows, j])
            read = np.array([sites[np.argmin(abs(sites - v))] for v in g[test, j]])
            for t in range(4):
                tree = DecisionTreeRegressor(min_samples_leaf=40, random_state=0)
                tree.fit(g[rows, j][:, None], z[rows, t] * residual[rows], sample_weight=w[rows])
                qr[test, j, t] = tree.predict(read[:, None])
    qr = qr @ back
    scale = abs(qr).max((0, 1))
    np.testing.assert_allclose(fluct(r).reduction.reduced.qr / scale, qr / scale, atol=1e-10)
    signed = ((a[:, None] == [0, 1]) - g) / g * [-1, 1]
    correction = share @ (signed[:, :, None] * qr).sum(1)
    arms = fluct(r).targeted.arms
    plugin = share @ (x * (np.asarray(arms[1.0]) - np.asarray(arms[0.0]))[:, None])
    span = 1 / np.diff(r.nuisance.scaler.scale(np.array([0.0, 1.0])))[0]
    beta = np.linalg.solve((x * share[:, None]).T @ x, plugin - correction) * span
    np.testing.assert_allclose((point(r) - beta) / se(r), 0, atol=1e-8)


@pytest.mark.parametrize("cross", ["in_sample", "pooled"])
def test_training_index(cross, monkeypatch):
    """Pooled fits train at each row's own index; in sample a weightless row adds no value."""
    import cleverly.estimators.reduced as module

    f = score_sample(5)
    f["wt"] = np.where(np.arange(len(f)) % 7 == 0, 0.0, 1.0)
    seen = []
    inner = module.cross_fit_companion

    def record(learner, design, *args, **kwargs):
        seen.append((np.asarray(design)[:, 0], kwargs["fit_mask"]))
        return inner(learner, design, *args, **kwargs)

    monkeypatch.setattr(module, "cross_fit_companion", record)
    opts = {"inputs": {"weights": "wt", "mechanism_law": "target"}}
    if cross == "pooled":
        opts |= {"cross_fit": True, "n_folds": 4, "q_bounds": (-100, 100)}
        opts["reduced_crossfit"] = "pooled"
    fit(f, **opts)
    assert seen
    a, w = f.A.to_numpy(), f.wt.to_numpy()
    for index, mask in seen:
        j = int(a[mask][0])
        own = f.p.to_numpy() if j else 1 - f.p.to_numpy()
        if cross == "pooled":
            np.testing.assert_allclose(index, own, rtol=0, atol=1e-15)
        else:
            assert np.isin(index[mask], index[mask & (w > 0)]).all()
            np.testing.assert_allclose(index[mask & (w > 0)], own[mask & (w > 0)], atol=1e-15)


def test_product_before_factors():
    f = score_sample(5)
    a, b = [
        fit(f, origin=h, product="first", cross_fit=True, n_folds=5, q_bounds=(-100, 100))
        for h in [0, 5]
    ]
    assert 1e-6 < abs(point(a)[1] - point(b)[1]) / se(a)[1] < 0.1


def test_cap():
    from cleverly.exceptions import ConvergenceWarning

    for u in (1, 0.001):
        with pytest.warns(ConvergenceWarning):
            r = fit(score_sample(5), unit=u, max_iter=1, step_bound=0.5)
        assert not fluct(r).converged and fluct(r).reduction.exit_reason == "cap"
        assert all(e.supplies_inference for e in r.estimates.values())


@pytest.mark.parametrize("size,rank", [(1e-6, 3), (1e-12, 2)])
def test_thin_direction(size, rank):
    from cleverly.estimators.targeting import _projection_tilt
    from cleverly.fluctuation._span import span_basis

    x, y, z = np.linalg.qr(np.random.default_rng(356).normal(size=(600, 3)))[0].T
    # The largest and smallest singular values are sqrt(2) and sqrt(2) * size
    # before column scaling. The two nearly parallel columns have equal norms.
    columns = np.column_stack((x + size * z, y, x - size * z))
    w = np.ones(len(x))
    scales = np.ones(3)
    assert span_basis(columns, w, scales)[0].shape[1] == rank
    result = _projection_tilt(
        (np.arange(len(x)) % 2).astype(float),
        np.full(len(x), 0.5),
        columns,
        scales,
        w,
        (0.0, 1.0),
        (0.01, 0.99),
        (),
    )
    assert result.converged
    np.testing.assert_allclose(result.score, 0, atol=1e-9)


def test_tied_split():
    """Forty treated rows per site give equal gains for the two adjacent cuts."""
    from cleverly.data import CausalData
    from cleverly.estimators._nuisance import NuisanceEstimates, Propensity
    from cleverly.fluctuation.iterative import InitialFit
    from cleverly.learners.crossfit import Folds
    from cleverly.utils.bounds import OutcomeScaler

    g = np.repeat([0.25, 1 / 3, 0.5], [200, 120, 64])
    a = np.concatenate([np.arange(n) < 40 for n in (200, 120, 64)])
    v = (-1.0) ** np.arange(len(g))
    r = a * v * np.repeat([-7, 2, 11], [200, 120, 64]) / 32
    rng = np.random.default_rng(356)
    expected = [np.where(g == 0.25, -7, 6.5) / 32, np.where(g == 0.5, 11, -2.5) / 32]
    q = np.full(len(v), 0.5)
    frame = pd.DataFrame({"A": a.astype(float), "Y": q + r, "V": v})
    for _ in range(20):
        i = rng.permutation(len(g))
        data = CausalData.from_frame(
            frame.iloc[i],
            outcome="Y",
            treatment="A",
            covariates=["V"],
            treatment_probabilities=g[i],
        )
        nu = NuisanceEstimates(
            propensity=Propensity(np.column_stack((1 - g[i], g[i])), (0.0, 1.0)),
            outcome=InitialFit(observed=q, arms={0.0: q, 1.0: q}),
            scaler=OutcomeScaler(0.0, 1.0),
            folds=Folds.single(len(v)),
        )
        for h in (0, 98.2):
            x = np.column_stack((np.ones(len(v)), v + h))[i]
            red = fit_reduced(
                data,
                nu,
                regression_learner=DecisionTreeRegressor(
                    max_depth=1, min_samples_leaf=40, random_state=0
                ),
                classification_learner=None,
                mechanism_residual_learner=None,
                g_bounds=(0.01, 0.99),
                families=("qr",),
                basis=x,
            )[0]
            slope = red.qr[:, 1] @ np.array([-h, 1])
            assert any(np.max(abs(slope - choice[i])) < 1e-12 for choice in expected)


def reduce_at(r, basis, **kwargs):
    return fit_reduced(
        r.data,
        kwargs.pop("nuisance", r.nuisance),
        regression_learner=LinearRegression(),
        classification_learner=LogisticRegression(),
        mechanism_residual_learner=LinearRegression(),
        g_bounds=(0.01, 0.99),
        basis=basis,
        **kwargs,
    )


@pytest.mark.parametrize("last", [True, False])
def test_mapping(monkeypatch, last):
    import cleverly.estimators.reduced as module

    f = score_sample(5)
    r = fit(f, known=False, cross_fit=True, n_folds=3, q_bounds=(-100, 100))
    v = f.age.to_numpy()
    x = np.column_stack((np.ones(len(v)), v, f.sex + 0.1 * v))
    if last:
        x = x[:, [1, 2, 0]]
    opts = {"crossfit": "foldwise"}
    full, _, _, slabs = reduce_at(r, x, **opts)
    assert len(slabs) == 3
    nu = replace(r.nuisance, reduced=full, inner=replace(r.nuisance.inner, reduced=slabs))
    for family in ("qr", "gr2", "gr1"):
        fresh, _, _, inner = reduce_at(r, x, nuisance=nu, families=(family,), **opts)
        for a, b in zip((fresh, *inner), (full, *slabs), strict=True):
            for key in ("qr", "gr2", "gr1"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    monkeypatch.setattr(
        module, "orthonormal_terms", lambda x, w: (x, (np.eye(3), np.ones(3), np.arange(3)))
    )
    raw, _, _, inner = reduce_at(r, x, **opts)
    for a, b in zip((raw, *inner), (full, *slabs), strict=True):
        for key in ("qr", "gr2", "gr1"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-10, rtol=0)


def test_basis_guard():
    r = fit(score_sample(5), known=False)
    n = r.data.n
    for x in (np.zeros((n, 1)), np.ones((n, 2)), np.ones((n, n + 1)), np.empty((n, 0))):
        with pytest.raises(ValueError, match="basis"):
            reduce_at(r, x)
    plain = reduce_at(r, None)[0]
    constant = reduce_at(r, np.ones((n, 1)))[0]
    for key in ("qr", "gr2"):
        np.testing.assert_allclose(
            getattr(constant, key)[:, :, 0], getattr(plain, key), atol=1e-12, rtol=0
        )
    np.testing.assert_array_equal(plain.gr1, constant.gr1)


def test_exact_wrong_nonlinear():
    from tests.unit import test_drtmle_projection as old

    class Wrong(LinearRegression):
        def predict(self, x):
            return 0.2 + np.asarray(x)[:, 0] ** 2

    law = old.Law(old.G_TIED, old.law.Q)
    basis = UserBasis(
        lambda x: np.column_stack((np.ones(len(x["W"])), x["W"] + 5)),
        ("constant", "w"),
        ("W",),
        "known",
    )
    est = old.estimator(
        old.G_TIED,
        old.Q_WRONG_ARM1,
        reduced_outcome_learner=Wrong(),
        effect_modification=EffectModification(basis, Modifiers(["W"])),
    )
    r = old.fit(law.frame, est, known=old.G_TIED)
    red = fluct(r).reduction
    g = old.G_TIED[law.w]
    p = np.column_stack((1 - g, g))
    expected = (0.2 + p**2)[:, :, None] * np.array([1, 5 + law.w.mean() + law.w.std()])
    np.testing.assert_allclose(red.reduced.qr, expected, rtol=0, atol=1e-12)
    c = ((law.a[:, None] == [0, 1]) - p) / p
    correction = (c[:, :, None] * expected * np.array([-1, 1])[None, :, None]).sum(1)
    assert np.max(abs(correction)) > 1
    np.testing.assert_allclose(correction.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(red.point_correction, 0, atol=1e-12)
    np.testing.assert_allclose(
        point(r), [law.beta[0] - 5 * law.beta[1], law.beta[1]], atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("kind", ["tree", "hgb"])
def test_three_arms(known, kind):
    f = score_sample(5)
    f.A = np.where(np.arange(len(f)) % 4 == 0, 2, f.A)
    probs = {0: (1 - f.p).to_numpy() * 0.75, 1: f.p.to_numpy() * 0.75, 2: np.full(len(f), 0.25)}
    opts = {
        "known": known,
        "inputs": {"treatment_probabilities": probs if known else None},
        "keep_learners": True,
        "kind": kind,
    }
    a, b = [fit(f, origin=h, **opts) for h in (0, 5)]
    same_fit(a, b, 5, 1)
    for r in (a, b):
        assert {(k.arm, k.term) for k in r.fitted_learners if k.nuisance == "qr"} == {
            (i, j) for i in range(3) for j in range(3)
        }


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize(
    "weighted,clustered", [(False, False), (False, True), (True, False), (True, True)]
)
def test_replays(tmp_path, known, weighted, clustered):
    from cleverly import load

    f = score_sample(5)
    f["wt"] = np.where(f.W > 0, 1.0, 2.0)
    f.loc[::13, "wt"] = 0
    f["cluster"] = np.arange(len(f)) // 5
    inputs = {}
    if weighted:
        inputs["weights"] = "wt"
    if clustered:
        inputs["id"] = "cluster"
    if known and weighted:
        inputs["mechanism_law"] = "target"
    a, b = [fit(f, origin=h, known=known, inputs=inputs, n_bootstrap=2) for h in (0, 5)]
    same_fit(a, b, 5, 1)
    for r in (a, b):
        for e in r.estimates.values():
            assert len(e.bootstrap.draws) == 2
        saved = load(r.save(tmp_path / f"fit{point(r)[0]}.joblib"))
        ret = saved.estimator.retarget(saved.data, saved.nuisance, estimands=("cate_projection",))[
            0
        ]
        np.testing.assert_allclose([e.psi for e in ret.values()], point(r), atol=1e-10, rtol=0)
        table = saved.diagnostics.truncation_curve(bounds=[0.01, 0.02]).to_frame()
        assert len(table) == 6

    def draws(r):
        return np.array([e.bootstrap.draws for e in r.estimates.values()])

    np.testing.assert_allclose(
        draws(a), np.array([[1, 5, 0], [0, 1, 0], [0, 0, 1]]) @ draws(b), atol=1e-8, rtol=0
    )


def test_repeats():
    from cleverly.sensitivity import omitted_variable_bounds

    f = score_sample(5)
    a, b = [
        fit(f, origin=h, cross_fit=True, n_folds=3, repeats=2, q_bounds=(-100, 100)) for h in (0, 5)
    ]
    for r in (a, b):
        assert omitted_variable_bounds(
            r, estimand="cate_projection[v]", cf_y=0.0, cf_d=0.0, assume_consistent_mechanism=True
        )
    assert abs(point(a)[1] - point(b)[1]) < 1e-6 * se(a)[1]
    for x, y in zip(a.repeats, b.repeats, strict=True):
        np.testing.assert_allclose(
            point(x), np.array([[1, 5, 0], [0, 1, 0], [0, 0, 1]]) @ point(y), rtol=0, atol=1e-8
        )


@pytest.mark.parametrize("known", [True, False])
def test_assessment(known, monkeypatch):
    import cleverly.estimators.reduced as module
    from cleverly.exceptions import CapabilityError
    from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding

    r = fit(score_sample(5), known=known)
    name = "cate_projection[v]"
    seen = []

    def record(x, w):
        seen.append(len(w))
        return orthonormal_terms(x, w)

    monkeypatch.setattr(module, "orthonormal_terms", record)
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.2))
    with pytest.raises(CapabilityError):
        simulated_confounding(r, estimand=name, grid=grid, random_state=5)
    check = r.diagnostics.learners(
        checks="swaps",
        estimand=name,
        alternatives={"alt": LinearRegression(fit_intercept=False)},
        random_state=1,
    )
    assert check.checks[0].status == "ran" and seen
    seen.clear()
    assert (
        r.diagnostics.refute(
            estimand=name, tests=["random_common_cause"], n_replicates=10, random_state=0
        ).tests
        and seen
    )


def test_cluster_and_replicate():
    from cleverly.exceptions import CapabilityError
    from tests.unit import test_replicate_projection_fits as rep

    f = score_sample(5)
    with pytest.raises(CapabilityError):
        fit(
            f,
            inputs={"id": np.arange(len(f)) // 50},
            cluster_variance="jackknife",
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
        )
    args = rep.design(rep.units(), "JK1")
    opts = {
        "terms": ("V",),
        "estimator": DRTMLE,
        "treatment_probabilities": {1: "p", 0: "p"},
        "reduced_outcome_learner": LinearRegression(),
    }
    with pytest.raises(CapabilityError):
        rep.point(*args, replicate_variance="refit", **opts)
    a = rep.point(*args, **opts)
    b = rep.point(args[0].assign(V=5 + args[0].V), args[1], **opts)
    np.testing.assert_allclose(point(a), [[1, 5], [0, 1]] @ point(b), atol=1e-10, rtol=0)
    np.testing.assert_allclose(se(a)[1], se(b)[1], atol=1e-10, rtol=0)


def test_silent():
    f = score_sample(5)
    f.sex = (np.arange(len(f)) < 24) * 1.0
    f.loc[:23, "Y"] = 20
    for h in (0, 5):
        r = fit(f, origin=h)
        assert [k for k, e in r.estimates.items() if not e.supplies_inference] == [
            "cate_projection[sex]"
        ]
        assert r.estimates["cate_projection[sex]"].deciding[0].silent


def test_empty_guard(monkeypatch):
    from cleverly.estimators import TMLE, reduced

    def unexpected(*args, **kwargs):
        pytest.fail("empty guard or arm means called the basis transform")

    monkeypatch.setattr(reduced, "orthonormal_terms", unexpected)
    f = score_sample(5)
    arm = fit(
        f,
        effect_modification=None,
        estimands=("ate",),
        reduced_outcome_learner=LinearRegression(),
        reduced_mechanism_residual_learner=LinearRegression(),
    )
    assert arm.nuisance.reduced.n_terms is None
    a = fit(f, guard=())
    b = fit(f, guard=("g",))
    c = (
        TMLE(
            outcome_learner=LinearRegression(),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
            effect_modification=a.estimator.effect_modification,
        )
        .fit(
            f,
            outcome="Y",
            treatment="A",
            covariates=["age", "sex", "W"],
            treatment_probabilities=f.p.to_numpy(),
        )
        .single()
    )
    for r in (a, b):
        assert fluct(r).reduction is None
        for fn in (point, se, curve):
            assert fn(r).tobytes() == fn(c).tobytes()


def test_target_weights():
    f = score_sample(5)
    basis = UserBasis(
        lambda x: np.column_stack((x["sex"], 1 - x["sex"])), ("a", "b"), ("sex",), "known"
    )
    spec = EffectModification(basis, Modifiers(["sex"]))
    a, b = [fit(f, target_weights=True, guard=g, effect_modification=spec) for g in ((), ("Q",))]
    assert fluct(b).converged
    np.testing.assert_array_equal(fluct(a).targeted.observed, fluct(b).targeted.observed)


@pytest.mark.parametrize("role", ["strata", "delta", "treatment_delta"])
def test_refused_before_reductions(role, monkeypatch):
    from cleverly.estimators import reduced
    from cleverly.exceptions import CapabilityError

    def unexpected(*args, **kwargs):
        pytest.fail("refusal reached the basis transform")

    monkeypatch.setattr(reduced, "orthonormal_terms", unexpected)
    f = score_sample(5)
    inputs = {"strata": ["sex"]}
    if role != "strata":
        f["observed"] = 1.0
        f.loc[::7, "observed"] = 0.0
        f.loc[::7, "Y" if role == "delta" else "A"] = np.nan
        inputs = {role: "observed"}
    with pytest.raises(CapabilityError):
        fit(f, known=False, inputs=inputs, n_bootstrap=2)
