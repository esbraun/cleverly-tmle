"""Checks on both forms of the guarded difference projection."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
from sklearn.tree import DecisionTreeRegressor

from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import DRTMLE
from cleverly.exceptions import CapabilityError

BOTH = ("Q", "g")
GUARDS = [BOTH, ("Q",), ("g",), ()]


def sample(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    v, w = rng.normal(size=(2, n))
    p = expit(0.45 * v + 0.2 * w)
    a = rng.binomial(1, p)
    y = rng.binomial(1, expit(0.3 * a + 0.5 * v * w - 0.3 * w))
    return pd.DataFrame({"V": v, "W": w, "A": a, "Y": y, "p": p})


def cubic():
    return make_pipeline(PolynomialFeatures(3, include_bias=False), LinearRegression())


def build(frame, known=True, guard=BOTH, *, mods=("V", "W"), inputs=None, **opts):
    params = {
        "outcome_learner": LogisticRegression(C=np.inf),
        "treatment_learner": LogisticRegression(C=np.inf),
        "reduced_outcome_learner": cubic(),
        "reduced_mechanism_residual_learner": cubic(),
        "reduced_treatment_learner": LogisticRegression(C=np.inf),
        "guard": guard,
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
        "effect_modification": EffectModification(
            Linear(list(mods)), Modifiers(list(mods)), "difference"
        ),
    }
    params.update(opts)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            DRTMLE(**params)
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["V", "W"],
                treatment_probabilities=frame.p.to_numpy() if known else None,
                **(inputs or {}),
            )
            .single()
        )


def point(r):
    return np.array([e.psi for e in r.estimates.values()])


def curve(r):
    return np.column_stack([e.influence_curve for e in r.estimates.values()])


def se(r):
    return np.array([e.plugin_std_error for e in r.estimates.values()])


def fluct(r):
    return r.fluctuations["effect_modification"]


def close(r, b, d):
    scale = d.std(0, ddof=1)
    assert max(abs(point(r) - b) * np.sqrt(len(d)) / scale) < 1e-8
    assert max(np.sqrt(np.mean((curve(r) - d) ** 2, axis=0)) / scale) < 1e-8


@pytest.mark.usefixtures("first_order_projections")
def test_declared_reference():
    f = sample()
    f.Y = 4 * f.Y - 1.5
    r = build(f, outcome_learner=LinearRegression(), q_bounds=(-2, 3))
    reduced = r.fluctuations["effect_modification"].reduction.reduced
    assert reduced.gr2 is None and reduced.bounded_gr1((0.01, 0.99)) is None
    n = len(f)
    X = np.column_stack((np.ones(n), f.V, f.W))
    a = f.A.to_numpy()
    p = f.p.to_numpy()
    y = (f.Y.to_numpy() + 2) / 5
    h = X * ((a - p) / (p * (1 - p)))[:, None]
    offsets = [logit(r.nuisance.outcome.arms[j]) for j in (0, 1)]
    shift = np.zeros(3)
    for _ in range(12):
        q = expit(np.choose(a, offsets) + h @ shift)
        shift += np.linalg.solve(h.T @ (h * (q * (1 - q))[:, None]), h.T @ (y - q))
    tau = np.zeros(n)
    c = np.zeros_like(X)
    for j, g in enumerate((1 - p, p)):
        sign = 2 * j - 1
        q = expit(offsets[j] + sign * (X @ shift) / g)
        tau += sign * q
        rows = a == j
        grid = g[rows]
        nearest = np.array([grid[np.argmin(abs(grid - x))] for x in g])
        qr = (
            np.vander(nearest, 4)
            @ np.linalg.lstsq(np.vander(grid, 4), (X * (y - q)[:, None])[rows], rcond=None)[0]
        )
        c += sign * qr * ((rows - g) / g)[:, None]
    inv = np.linalg.inv(X.T @ X / n)
    b = inv @ (X.T @ tau / n - c.mean(0))
    d = X * (tau - X @ b)[:, None] + h * (y - expit(np.choose(a, offsets) + h @ shift))[:, None] - c
    close(r, 5 * b, 5 * d @ inv)
    np.testing.assert_allclose(fluct(r).reduction.point_correction, 5 * c.mean(0), atol=1e-12)


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("guard", GUARDS)
def test_stability(known, guard):
    f = sample(3, 600)
    jitter = np.random.default_rng(1).uniform(-1e-12, 1e-12, len(f))

    class Perturb(LogisticRegression):
        def predict_proba(self, x):
            p = expit(logit(super().predict_proba(x)[:, 1]) + jitter)
            return np.column_stack((1 - p, p))

    r = build(f, known, guard)
    s = build(
        f.assign(p=expit(logit(f.p) + jitter)), known, guard, treatment_learner=Perturb(C=np.inf)
    )
    assert max(abs(point(s) - point(r)) / se(r)) < 1e-8


@pytest.mark.parametrize("guard,ordinary", [(BOTH, ("Q",)), (("g",), ())])
@pytest.mark.parametrize("folds", [0, 2, 5])
def test_equation_ten_absent(guard, ordinary, folds):
    opts = {"cross_fit": bool(folds), "n_folds": folds or 5}
    if folds == 2 and guard == BOTH:
        opts["reduced_crossfit"] = "pooled"
    f = sample()
    a, b = [build(f, guard=g, **opts) for g in [guard, ordinary]]
    for fn in (point, se, curve):
        np.testing.assert_array_equal(fn(a), fn(b))
    for r in a, b:
        assert fluct(r).mechanism is None
        str(r.summary())
    for x, y in zip(a.estimates.values(), b.estimates.values(), strict=True):
        assert x.inference == y.inference
        assert x.support.label == y.support.label
        if x.supplies_inference:
            np.testing.assert_array_equal(x.ci, y.ci)


@pytest.mark.parametrize(
    "learner,label",
    [
        (DecisionTreeRegressor(max_depth=3), "experimental"),
        (
            make_pipeline(SplineTransformer(n_knots=100, degree=1), LinearRegression()),
            "experimental",
        ),
        (cubic(), "supported"),
    ],
)
def test_label(learner, label):
    r = build(
        sample(), reduced_outcome_learner=learner, reduced_treatment_learner=DecisionTreeRegressor()
    )
    assert {e.support.label for e in r.estimates.values()} == {label}


def test_slots():
    f = sample()
    for guard in BOTH, ("g",):
        opts = {"reduced_mechanism_residual_learner": None}
        if guard == ("g",):
            opts["reduced_outcome_learner"] = None
        build(f, True, guard, **opts)
        with pytest.raises(CapabilityError):
            build(f, False, guard, **opts)


@pytest.mark.parametrize("option", [{"max_outer": 2}, {"update_order": "benkeser"}])
def test_options(option):
    with pytest.raises(CapabilityError):
        build(sample(), **option)
    build(sample(), guard=(), **option)


@pytest.mark.parametrize("stopping", ["relative", "scaled_var", "sample_size"])
@pytest.mark.parametrize("iterate", ["best", "last"])
@pytest.mark.parametrize("bound", [None, 0.1])
@pytest.mark.usefixtures("first_order_projections")
def test_ordinary(stopping, iterate, bound):
    f = sample()
    a, b = [
        build(f, guard=g, stopping=stopping, iterate=iterate, step_bound=bound) for g in (BOTH, ())
    ]
    for field in ["epsilon", "score", "score_initial"]:
        np.testing.assert_array_equal(getattr(fluct(a), field), getattr(fluct(b), field))
    np.testing.assert_array_equal(fluct(a).targeted.observed, fluct(b).targeted.observed)
    X = np.column_stack((np.ones(len(f)), f.V, f.W))
    residual = np.linalg.solve(X.T @ X / len(f), fluct(a).score) * a.nuisance.scaler.range
    np.testing.assert_allclose(curve(a).mean(0), residual, atol=1e-13)
    if stopping == "relative" and bound is None:
        assert max(abs(residual) / se(a)) < 1e-10


@pytest.mark.parametrize("guard", [BOTH, ("g",), ("Q",)])
def test_cut(guard):
    f = sample()
    r = build(f, guard=guard)
    with pytest.raises(CapabilityError):
        r.estimator.retarget(
            r.data, r.nuisance, estimands=("cate_projection",), g_bounds=(0.4, 0.6)
        )


@pytest.mark.parametrize("where", [0.8, 0.65])
def test_nearest(where):
    f = sample(n=1000 if where == 0.8 else 300)
    sites = [0.48, 0.49, 0.5, 0.51] + ([0.8] if where == 0.65 else [])
    f.p = np.resize(sites, len(f))
    f.loc[: len(f) // 100 - 1, ["p", "A"]] = [where, 0]
    r = build(f)
    ordinary = build(f, guard=())
    assert max(abs(point(r) - point(ordinary)) / se(ordinary)) < 1
    np.testing.assert_allclose(fluct(r).reduction.nearest_distance, [0, where - 0.51])
    for j in (0, 1):
        grid = f.p[j == f.A].unique()
        nearest = np.array([min(sorted(grid), key=lambda v: abs(v - x)) for x in f.p])
        qr = fluct(r).reduction.reduced.qr[:, j]
        np.testing.assert_allclose(
            qr[0], qr[np.flatnonzero((j == f.A) & (f.p == nearest[0]))[0]], atol=1e-12
        )


@pytest.mark.parametrize("linear", [False, True])
def test_recoding(linear):
    f = sample(0, 60)
    opts = {"reduced_outcome_learner": LinearRegression() if linear else cubic()}
    from sklearn.dummy import DummyClassifier

    opts["outcome_learner"] = DummyClassifier()
    a = build(f, **opts)
    b = build(f.assign(V=2 * f.V + 3), **opts)
    mapped = np.array([[1, 3, 0], [0, 2, 0], [0, 0, 1]]) @ point(b)
    assert max(abs(mapped - point(a)) / se(a)) < 1e-8


@pytest.mark.usefixtures("first_order_projections")
def test_wrong_reduction():
    from sklearn.dummy import DummyRegressor

    from tests.unit import test_drtmle_projection as old

    l = old.Law(old.G_TIED, old.law.Q)
    est = old.estimator(
        old.G_TIED,
        old.Q_WRONG_ARM1,
        reduced_outcome_learner=DummyRegressor(strategy="constant", constant=0.2),
    )
    r = old.fit(l.frame, est, known=old.G_TIED)
    np.testing.assert_allclose(point(r), l.beta, atol=old.EXACT)
    # Both standardized targets predict 0.2. Undo centering and scaling of W.
    expected = 0.2 * np.array([1, l.w.mean() + l.w.std()])
    qr = fluct(r).reduction.reduced.qr
    np.testing.assert_allclose(qr, np.broadcast_to(expected, qr.shape), rtol=0, atol=1e-12)
    for i in l.frame.drop_duplicates().index:
        w = np.zeros(len(l.frame))
        w[i] = 1

        def moved(h, w=w):
            return point(
                old.fit(
                    l.frame.assign(w=1 + h * w),
                    est,
                    known=old.G_TIED,
                    weights="w",
                    mechanism_law="target",
                )
            )

        step = 1e-3
        derivative = (moved(step) - moved(-step)) * len(w) / (2 * step)
        np.testing.assert_allclose(derivative, curve(r)[i], atol=1e-8)


@pytest.mark.parametrize("kind", ["linear", "cubic", "constant", "three"])
@pytest.mark.usefixtures("first_order_projections")
def test_estimated_reference(kind):
    from scipy.linalg import qr

    f = sample()

    class Sites(LogisticRegression):
        def predict_proba(self, x):
            p = (
                np.full(len(x), 0.5)
                if kind == "constant"
                else np.select(
                    [np.asarray(x)[:, 0] < -0.5, np.asarray(x)[:, 0] > 0.5], [0.35, 0.65], 0.5
                )
            )
            return np.column_stack([1 - p, p])

    linear = kind == "linear"
    mods = ["V"] if linear else ["V", "W"]
    learner = LinearRegression if linear else cubic
    r = build(
        f,
        False,
        mods=mods,
        reduced_outcome_learner=learner(),
        treatment_learner=Sites()
        if kind in ("three", "constant")
        else LogisticRegression(C=np.inf),
    )
    nu = r.nuisance
    g = nu.propensity.arm(1.0)
    X = np.column_stack([np.ones(len(f)), f[mods]])
    a = f.A.to_numpy()
    y = nu.scaler.scale(r.data.outcome)
    q = [logit(nu.outcome.arms[j]) for j in (0, 1)]

    def move(target, off, h):
        # Keep independent columns by pivoted QR, then solve in those coordinates.
        _, R, piv = qr(h, mode="economic", pivoting=True)
        keep = piv[: np.linalg.matrix_rank(R)]
        H = h[:, keep]
        b = np.zeros(h.shape[1])
        for _ in range(15):
            p = expit(off + h @ b)
            b[keep] += np.linalg.lstsq(
                H * np.sqrt(p * (1 - p))[:, None], (target - p) / np.sqrt(p * (1 - p)), rcond=None
            )[0]
        return b

    def h8(p):
        return [-X / (1 - p[:, None]), X / p[:, None]]

    def obs(xs):
        return np.where(a[:, None] == 1, xs[1], xs[0])

    h = h8(g)
    b = move(y, np.choose(a, q), obs(h))
    q = [x + z @ b for x, z in zip(q, h, strict=True)]
    C = []
    for j, p in enumerate([1 - g, g]):
        rows = a == j
        target = X * (y - expit(q[j]))[:, None]
        C.append(learner().fit(p[rows, None], target[rows]).predict(p[:, None]) / p[:, None])
    H = np.column_stack([-C[0], C[1]])
    from cleverly.fluctuation._span import span_basis

    sizes = np.sqrt(np.mean(np.column_stack(h) ** 2, axis=0))
    u, back = span_basis(H, np.ones(len(f)), sizes)
    assert u.shape[1] == np.linalg.matrix_rank(H)
    np.testing.assert_allclose(H @ back, u, atol=1e-10)
    gs = expit(logit(g) + H @ move(a, logit(g), H))
    np.testing.assert_allclose(fluct(r).mechanism.propensity, gs, atol=1e-9, rtol=0)
    extra = []
    for j, p in enumerate([1 - gs, gs]):
        z = expit(q[j])[:, None]
        ind = (a == j).astype(float)
        g1 = LogisticRegression(C=np.inf).fit(z, ind).predict_proba(z)[:, 1]
        extra.append(
            np.column_stack([cubic().fit(z, x * (ind - p) / p).predict(z) for x in X.T])
            / g1[:, None]
        )
    zero = np.zeros_like(X)
    h = h8(gs)
    joint = [np.column_stack([h[0], extra[0], zero]), np.column_stack([h[1], zero, extra[1]])]
    b = move(y, np.choose(a, q), obs(joint))
    Q = [expit(x + z @ b) for x, z in zip(q, joint, strict=True)]
    tau = Q[1] - Q[0]
    M = np.linalg.inv(X.T @ X / len(y))
    beta = M @ (X.T @ tau / len(y))
    resid = y - np.choose(a, Q)
    D = (
        X * (tau - X @ beta)[:, None]
        + obs(h) * resid[:, None]
        - (C[1] + C[0]) * (a - gs)[:, None]
        - obs(extra) * ((2 * a - 1) * resid)[:, None]
    )
    close(r, beta * nu.scaler.range, D @ M * nu.scaler.range)
    assert r.diagnostics.corrections().passed
    record = fluct(r).reduction
    assert record.converged and record.rounds == 1
    assert max(abs(record.score_initial)) > 1e-6
    np.testing.assert_allclose(record.score, 0, atol=1e-9)
    assert record.score.size == 2 * X.shape[1]


def test_index():
    from types import SimpleNamespace

    from cleverly.estimators.reduced import ReducedSet
    from cleverly.inference.influence import reduced_correction_parts

    red = ReducedSet(np.full((1, 2, 2), 0.2), None, None, (0.0, 1.0), (0.01, 0.99))
    parts = reduced_correction_parts(
        np.ones(1),
        SimpleNamespace(observed=np.ones(1)),
        np.ones(1),
        red,
        np.array([0.5]),
        bounds=(0.01, 0.99),
        guard=("Q",),
        mechanism_index=np.array([[0.6, 0.4]]),
    )
    np.testing.assert_array_equal(parts.d_g[1.0], 0.25)


def test_count():
    calls = []

    class Counting(LinearRegression):
        def fit(self, *args, **kwargs):
            calls.append(1)
            return super().fit(*args, **kwargs)

    r = build(sample(), reduced_outcome_learner=Counting())
    assert len(calls) == 12
    assert r.estimator._planned_fits(r.data).total_fits == len(calls) + 1


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("guard", GUARDS)
def test_replays(tmp_path, known, guard):
    from cleverly import load

    f = sample(n=500)
    f["wt"] = np.where(f.V > 0, 1.0, 2.0)
    f["unit"] = np.arange(len(f)) // 5
    inputs = {"weights": "wt", "id": "unit"}
    if known:
        inputs["mechanism_law"] = "target"
    r = build(f, known, guard, inputs=inputs, n_bootstrap=2)
    assert all(e.bootstrap is not None for e in r.estimates.values())
    for fit in r, load(r.save(tmp_path / "fit.joblib")):
        np.testing.assert_array_equal(point(fit), point(r))
        assert fit.validate()["score_equations"]
        str(fit.summary())
        str(fit.diagnostics.score_equations())
        if fluct(fit).reduction is not None:
            assert fit.diagnostics.corrections().passed
        retarget = fit.estimator.retarget(fit.data, fit.nuisance, estimands=("cate_projection",))[0]
        np.testing.assert_allclose([e.psi for e in retarget.values()], point(fit), atol=1e-10)
        table = fit.diagnostics.truncation_curve(bounds=[0.01, 0.02]).to_frame()
        assert len(table) == 6


@pytest.mark.parametrize("guard,ordinary", [(BOTH, ("Q",)), (("g",), ())])
def test_estimated_weights(guard, ordinary):
    f = sample()
    f["wt"] = np.where(f.V > 0, 1.0, 2.0)
    inputs = {"weights": "wt", "mechanism_law": "target", "weights_estimated": True}
    a, b = [build(f, guard=g, inputs=inputs) for g in [guard, ordinary]]
    for fn in (point, se, curve):
        np.testing.assert_array_equal(fn(a), fn(b))
    for x, y in zip(a.estimates.values(), b.estimates.values(), strict=True):
        assert x.inference == y.inference
        assert x.support.label == y.support.label
        if x.supplies_inference:
            np.testing.assert_array_equal(x.ci, y.ci)


def test_slabs(monkeypatch):
    from cleverly.fluctuation import iterative

    steps = []
    original = iterative.apply_logistic

    def trace(initial, model, epsilon, floor):
        steps.append(epsilon.copy())
        return original(initial, model, epsilon, floor)

    monkeypatch.setattr(iterative, "apply_logistic", trace)

    f = sample(n=500)

    class Split(LogisticRegression):
        def fit(self, x, y, sample_weight=None):
            self.classes_ = np.array([0.0, 1.0])
            self.cut_ = np.mean(np.asarray(x)[:, 1])
            return self

        def predict_proba(self, x):
            p = (np.asarray(x)[:, 1] > self.cut_).astype(float)
            return np.column_stack((1 - p, p))

    r = build(
        f,
        cross_fit=True,
        n_folds=3,
        outcome_learner=Split(),
        reduced_outcome_learner=LinearRegression(),
    )
    fit = fluct(r)
    x = np.column_stack([np.ones(len(f)), f.V, f.W])
    y = r.nuisance.scaler.scale(r.data.outcome)
    grid = f.p.to_numpy()
    arm = f.A.to_numpy()
    assert steps and len(steps) == 4 * fit.n_iter
    pinned = False
    for fold, (train, test) in enumerate(r.nuisance.folds):
        prediction = fit.carried[fold].observed
        np.testing.assert_array_equal(prediction[test], fit.targeted.observed[test])
        floor = fit.outcome_floor
        start = r.nuisance.inner.outcome[fold].observed
        current = np.clip(start, floor.lower, floor.upper)
        pinned |= np.any((current == floor.lower) | (current == floor.upper))
        H = x * ((arm - grid) / (grid * (1 - grid)))[:, None]
        for step in steps[::4]:
            current = expit(logit(current) + H @ step)
            if floor.every_step:
                current = np.clip(current, floor.lower, floor.upper)
        np.testing.assert_allclose(prediction, current, atol=1e-10)
        for other, (_, held) in enumerate(r.nuisance.folds):
            if fold == other:
                continue
            use = np.setdiff1d(train, held)
            expected = (f.V.iloc[held].to_numpy() > f.V.iloc[use].mean()).astype(float)
            np.testing.assert_allclose(
                r.nuisance.inner.outcome[fold].observed[held],
                np.clip(expected, floor.lower, floor.upper),
                atol=0.001,
            )

        for j in (0, 1):
            rows = train[arm[train] == j]
            g = grid if j else 1 - grid
            nearest = np.array([min(sorted(g[rows]), key=lambda v: abs(v - p)) for p in g[test]])
            design = np.column_stack([np.ones(len(rows)), g[rows]])
            target = x[rows] * (y[rows] - prediction[rows])[:, None]
            coef = np.linalg.lstsq(design, target, rcond=None)[0]
            np.testing.assert_allclose(
                fit.reduction.reduced.qr[test, j], coef[0] + nearest[:, None] * coef[1], atol=1e-11
            )
    assert pinned and len(fit.carried) == 3


def test_sensitivity():
    from cleverly.sensitivity import (
        ConfounderStrengthGrid,
        omitted_variable_bounds,
        simulated_confounding,
    )

    r = build(sample())
    name = "cate_projection[W]"
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.2))
    with pytest.raises(CapabilityError):
        simulated_confounding(r, estimand=name, grid=grid, random_state=5)
    assert r.diagnostics.refute(
        estimand=name, tests=["random_common_cause"], n_replicates=10, random_state=0
    ).tests
    assert omitted_variable_bounds(
        r, estimand=name, cf_y=0.0, cf_d=0.0, assume_consistent_mechanism=True
    )


def test_jackknife():
    f = sample(n=500)
    f["unit"] = np.arange(len(f)) // 25
    with pytest.raises(CapabilityError):
        build(
            f,
            inputs={"id": "unit"},
            cluster_variance="jackknife",
            cross_fit=True,
            n_folds=3,
            reduced_outcome_learner=LinearRegression(),
        )


def test_repeats():
    r = build(sample(), repeats=2, cross_fit=True, n_folds=3)
    assert r.diagnostics.corrections().passed


def test_identity():
    from types import SimpleNamespace

    from cleverly.validation.drtmle import _term_rows

    red = SimpleNamespace(
        reduced=SimpleNamespace(arms=(0.0, 1.0), n_terms=1),
        point_correction=[0.02],
        score=[],
        nearest_distance=[0.0, 0.0],
    )
    nu = SimpleNamespace(
        effect_modification=SimpleNamespace(pair=(1.0, 0.0), terms=("x",)),
        propensity=SimpleNamespace(n_arms=2, simplex=True),
    )
    parts = SimpleNamespace(d_g={1.0: np.array([[0.03]]), 0.0: np.array([[0.01]])})
    rows = _term_rows(
        0,
        SimpleNamespace(arm_label=str),
        nu,
        red,
        None,
        parts,
        weights=np.ones(1),
        scale=1.0,
        clipped=0,
        margin=0.0,
    )
    (identity,) = [row for row in rows if row.equation == "point_correction"]
    assert identity.reported == pytest.approx(0.02)
    assert abs(identity.residual) < 1e-16


def test_replicate_design():
    from tests.unit import test_replicate_projection_fits as rep

    r = rep.point(
        *rep.design(rep.units(), "JK1"),
        terms=("V",),
        estimator=DRTMLE,
        treatment_probabilities={1: "p", 0: "p"},
    )
    assert fluct(r).reduction.point_correction is not None
    assert np.isfinite(se(r)).all()


@pytest.mark.parametrize("guard", [BOTH, ("Q",)])
def test_two_fold_default_refuses_leave_two_out(guard):
    with pytest.raises(CapabilityError, match=r"three|3"):
        build(sample(), guard=guard, cross_fit=True, n_folds=2)


def test_nearest_excludes_weightless_sites():
    f = sample()
    f.p = np.resize([0.375, 0.625], len(f))
    f["wt"] = 1.0
    f.loc[:1, "p"] = 0.75
    f.loc[:1, "A"] = [0, 1]
    f.loc[1, "wt"] = 0.0
    f.loc[2, ["wt", "p", "A"]] = [0.0, 0.875, 0]
    r = build(f, inputs={"weights": "wt", "mechanism_law": "target"})
    record = fluct(r).reduction
    np.testing.assert_allclose(record.nearest_distance, [0, 0.125])
    nearest = np.flatnonzero((f.A == 1) & (f.p == 0.625))[0]
    np.testing.assert_allclose(record.reduced.qr[0, 1], record.reduced.qr[nearest, 1])


@pytest.mark.parametrize(("origin", "spread"), [(0, 1), (98.2, 0.9)])
@pytest.mark.parametrize("unit", [1, -1e-6, 1e6])
def test_span_separates_roundoff_from_signal(origin, spread, unit):
    from cleverly.fluctuation._span import span_basis, term_sizes

    weights = np.array([1.0, 2.0, 2.0, 1.0, 0.0])
    sign = np.array([-1.0, 1.0, -1.0, 1.0, 1.0])
    modifier = unit * (origin + spread * sign)
    terms = np.column_stack([np.ones(5), modifier])
    factors = np.array([[2.0], [4.0], [2.0], [4.0], [1e15]])
    sizes = term_sizes(terms, factors, weights)
    expected = np.sqrt((4 * (origin - spread) ** 2 + 16 * (origin + spread) ** 2) / 2)
    np.testing.assert_allclose(sizes, [np.sqrt(10), abs(unit) * expected])
    noise = np.finfo(float).eps * np.array([1.0, -1.0, -1.0, 1.0, 1e25])
    signal = 1e-6 * unit * spread * sign
    h = np.column_stack([noise, signal]) * factors
    u, back = span_basis(h, weights, sizes)
    assert u.shape == (5, 1)
    np.testing.assert_array_equal(back[0], 0)
    np.testing.assert_allclose(h @ back, u)
    np.testing.assert_allclose(np.average(u**2, weights=weights, axis=0), 1)


def test_all_noise_tilt_is_already_solved():
    from cleverly.estimators.targeting import _projection_tilt

    a = np.tile([0.0, 1.0], 10)
    g = np.full_like(a, 0.4)
    h = np.column_stack([a, 1 - a]) * 1e-15
    fit = _projection_tilt(
        a, g, h, np.ones(2), np.ones_like(a), (0.0, 1.0), (0.01, 0.99), ((g, h),)
    )
    assert fit.converged and fit.n_iter == 0 and fit.failure is None
    np.testing.assert_array_equal(fit.epsilon, 0)
    np.testing.assert_array_equal(fit.propensity, g)
    np.testing.assert_array_equal(fit.carried[0], g)
    np.testing.assert_array_equal(fit.score, fit.score_initial)


def test_three_arm_tilt_filters_each_term_with_its_own_size():
    from cleverly.estimators.targeting import _projection_tilt

    a = np.tile([0.0, 1.0, 2.0], 20)
    g = np.tile([0.25, 0.25, 0.5], (len(a), 1))
    h = np.full((len(a), 6), 1e-15)
    # Only term two on the middle arm survives, at exactly 1e-6 of its size.
    h[:, 4] = 1e-12
    sizes = np.array([1.0, 1.0, 1.0, 1.0, 1e-6, 1.0])
    fit = _projection_tilt(a, g, h, sizes, np.ones_like(a), (0.0, 1.0, 2.0), (0.01, 0.99), ())
    np.testing.assert_array_equal(fit.propensity[:, [0, 2]], g[:, [0, 2]])
    np.testing.assert_allclose(fit.propensity[:, 1], 1 / 3)


@pytest.mark.parametrize(("origin", "spread"), [(0, 1), (98.2, 0.9)])
def test_projection_uses_target_and_score_divisors(monkeypatch, origin, spread):
    from cleverly.estimators import targeting

    spans = []
    original = targeting.span_basis

    def capture(h, w, sizes):
        spans.append((h, sizes))
        return original(h, w, sizes)

    monkeypatch.setattr(targeting, "span_basis", capture)
    frame = sample()
    frame.V = origin + spread * np.sign(frame.V)
    r = build(frame, False, mods=("V",))
    fit = fluct(r)
    reduced = fit.reduction.reduced
    bounds = fit.reduction.bounds
    terms = np.column_stack([np.ones(len(frame)), frame.V])
    g = np.clip(r.nuisance.propensity.arm(1.0), *bounds)
    t = np.clip(fit.mechanism.propensity, *reduced.g_bounds)
    b = np.clip(reduced.gr1, *bounds)
    (tilt, tilt_sizes), (joint, joint_sizes) = spans

    def rms(x):
        return np.sqrt(np.mean(x**2, axis=0))

    for j, term in enumerate(terms.T):
        for a in (0, 1):
            col = 2 * j + a
            assert tilt_sizes[col] == pytest.approx(rms(term / (g if a else 1 - g)))
            target = term / (t if a else 1 - t)
            score = (frame.A.to_numpy() == a) * target / b[:, a]
            assert joint_sizes[2 + col] == pytest.approx(rms(score))
    np.testing.assert_allclose(joint_sizes[:2], rms(joint[:, :2]))
    assert np.all(rms(tilt) > 1e-12 * tilt_sizes)
    assert np.all(rms(joint) > 1e-12 * joint_sizes)


def test_span_drops_the_boundary_before_scaling():
    from cleverly.fluctuation._span import span_basis

    h = np.eye(4) * 2e-12
    u, back = span_basis(h, np.ones(4), np.array([1.0, 2.0, 0.5, 1.0]))
    assert u.shape == (4, 1)
    np.testing.assert_array_equal(back[[0, 1, 3]], 0)
    np.testing.assert_allclose(h @ back, u)


@pytest.mark.parametrize("folds", [0, 3])
def test_the_tilt_solves_with_probabilities_outside_the_bounds(folds):
    """Q_r is read at the bounded probability that divides it, in the rows and in each slab."""
    rng = np.random.default_rng([1, 1000, 7])
    v, w = rng.normal(size=(2, 1000))
    p = expit(1.2 * v - 0.8 * w)
    a = (rng.random(1000) < p).astype(int)
    y = (rng.random(1000) < expit(-0.3 + 0.4 * a * (1 + v) + 0.8 * v * w + 0.5 * w)).astype(int)
    frame = pd.DataFrame({"V": v, "W": w, "A": a, "Y": y, "p": p})
    ranges = []

    class Recording(LinearRegression):
        def fit(self, X, y, sample_weight=None):
            ranges.append((X[:, 0].min(), X[:, 0].max()))
            return super().fit(X, y, sample_weight)

    learner = make_pipeline(PolynomialFeatures(3, include_bias=False), Recording())
    r = build(
        frame, False, cross_fit=bool(folds), n_folds=folds or 5, reduced_outcome_learner=learner
    )
    fit = fluct(r)
    low, high = fit.reduction.bounds
    raw = r.nuisance.propensity.arm(1.0)
    outside = (raw < low) | (raw > high)
    assert outside.sum() >= 3
    assert fit.reduction.converged
    np.testing.assert_allclose(fit.mechanism.score, 0, atol=1e-9)
    # The last pass over two arms and three terms trains the Q_r of the tilt.
    last = np.array(ranges[-6 * max(folds, 1) :])
    assert last.min() >= low and last.max() <= high
    assert last.min() == low or last.max() == high
    # One fit of Q_r gives every row beyond a bound the value at that bound.
    if not folds:
        for side in (raw < low, raw > high):
            rows = fit.reduction.reduced.qr[side]
            np.testing.assert_allclose(rows, np.broadcast_to(rows[:1], rows.shape), atol=1e-12)
