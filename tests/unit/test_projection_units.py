"""Working projections under changes of origin and scale."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cleverly import msm
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.validation.refute import _msm_reference

ORIGINS = [(310, 0.5), (1950, 10), (2015, 3)]
UNITS = [*ORIGINS, (0, 1e12), (0, 1e-12)]
COEFFICIENT = 1e-9
CURVE = 1e-7


@pytest.mark.parametrize("n", [1200, 60000])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize(("m", "s"), [(0, 1), *UNITS, (45000.13, 1)])
def test_four_atoms(n, split, m, s):
    z = np.tile([-1.0, 1.0], n // 2)
    x = np.column_stack((np.ones(n), m + s * z))
    q = 0.5 + 0.2 * z
    noise = np.tile([-0.1, -0.1, 0.1, 0.1], n // 4)
    w = np.ones(n)
    step = 19 if n == 1200 else 997
    starts = range(0, 61 * step, step) if split else [0]

    def tiles():
        for start in starts:
            rows = slice(start, start + step if split and start < 60 * step else n)
            yield x[rows, None, :], w[rows, None], q[rows, None], w[rows]

    fit = msm.solve_projection_tiles(tiles, n, 2)
    transform = np.array([[1, m], [0, s]])
    curve = np.linalg.solve(fit.jacobian, (x * (noise + q - x @ fit.beta)[:, None]).T).T
    mapped = curve @ transform.T
    hard = m == 45000.13
    assert fit.converged and fit.n_iter == 0
    np.testing.assert_allclose(
        transform @ fit.beta, [0.5, 0.2], atol=1e-6 if hard else COEFFICIENT, rtol=0
    )
    np.testing.assert_allclose(
        mapped, np.column_stack((noise, z * noise)), atol=0.005 if hard else CURVE, rtol=0
    )
    np.testing.assert_allclose(
        mapped.std(axis=0) / np.sqrt(n), 0.1 / np.sqrt(n), rtol=0.03 if hard else 1e-6
    )


def test_effect_difference_is_refined(monkeypatch):
    from cleverly import effect_modification as effects

    z = np.tile([-1.0, 1.0], 600)
    w = np.tile([1.0, 1.0, 2.0, 2.0], 300)
    x = np.column_stack((np.ones_like(z), 45000.13 + z))
    q = np.column_stack((np.full_like(z, 0.3), 0.8 + 0.2 * z))
    model = effects.EffectModificationSet(("1", "x"), x, (0, 1), (1, 0), "difference")

    def gap():
        beta = model.project(q, w).beta
        return np.max(abs(np.array([[1, 45000.13], [0, 1]]) @ beta - [0.5, 0.2]))

    assert gap() < COEFFICIENT
    monkeypatch.setattr(effects, "_refine_projection", lambda *args: None)
    assert gap() > 1e-7


@pytest.mark.parametrize("axis", ["arms", "regimens", "histories at node 3"])
def test_rank_units(axis):
    z, v = np.random.default_rng(388).normal(size=(2, 1200))
    terms = ["1", "z", "y"]
    messages = set()
    for scale in 10.0 ** np.arange(-12, 13):
        for y in (2 * z, 2 * z + 1e-7 * v, np.round(2 * z, 6), 0 * z, 0 * z + 310):
            x = np.column_stack((np.ones_like(z), z, scale * y))
            with pytest.raises(DataError) as exc:
                msm.check_projection_rank(x.T @ x, terms, axis=axis)
            assert type(exc.value) is DataError
            messages.add(str(exc.value))
        x = np.column_stack((np.ones_like(z), z, scale * (2 * z + 0.001 * v)))
        assert msm.check_projection_rank(x.T @ x, terms, axis=axis) is None
    assert len(messages) == 1
    message = messages.pop()
    assert str(terms) in message and axis in message


def _point(m, s, binary=False):
    rng = np.random.default_rng(1)
    z, w = rng.normal(size=(2, 600))
    a = rng.binomial(1, 0.5, 600)
    y = 0.5 * z + 0.3 * w + 0.2 * a + rng.normal(size=600)
    frame = pd.DataFrame({"Y": y, "A": a, "V": m + s * ((z > 0) if binary else z), "W": w})
    return (
        TMLE(
            random_state=3,
            simultaneous=False,
            cross_fit=False,
            msm=msm.MSM.linear(modifiers=("V",)),
            outcome_learner=make_pipeline(StandardScaler(), LinearRegression()),
            treatment_learner=make_pipeline(StandardScaler(), LogisticRegression()),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["V", "W"])
        .single()
    )


@pytest.mark.parametrize(("m", "s"), [(0, 1), (310, 0.5), (0, 1e12), (0, 1e-12)])
def test_point_reference(m, s):
    result = _point(m, s)
    refs = [_msm_reference(result, f"msm[{term}]") for term in result.nuisance.msm.terms]
    assert [r.exact for r in refs] == [False, True, False, True]
    assert abs(refs[2].value * s - 0.5388144594) < COEFFICIENT


@pytest.mark.parametrize(("s", "binary"), [(1e-12, True), (1e-13, False)])
def test_tiny_modifier(s, binary):
    result = _point(0, s, binary)
    with pytest.raises(CapabilityError):
        msm.working_model_means(result)


def test_rank_boundaries(monkeypatch):
    from cleverly.estimators._projection_rank import unidentified_terms

    terms = ("1", "V")
    assert msm.check_projection_rank(np.empty((0, 0)), ()) is None
    assert msm._raw_rank(np.diag([1.0, 1e-10]))
    for value in [0.0, -1e-15, np.nan, np.inf]:
        with pytest.raises(DataError):
            msm.check_projection_rank(np.diag([1.0, value]), terms)
    bad = np.array([[1.0, 2e6], [2e6, 1e12]])
    with pytest.raises(DataError):
        msm._check_rank(bad, terms, "histories", DataError, estimated=True)
    z = np.tile([-1.0, 1.0], 600)
    for origin in [49999, 50001]:
        x = np.column_stack((np.ones_like(z), origin + z))
        if origin == 49999:
            msm.check_projection_rank(x.T @ x, terms)
        else:
            with pytest.raises(DataError):
                msm.check_projection_rank(x.T @ x, terms)
    monkeypatch.setattr(np.linalg, "eigh", lambda _: (np.array([1e-10, 1.0]), np.eye(2)))
    assert unidentified_terms(np.eye(2)) == (0,)


@pytest.mark.parametrize(("m", "s"), ORIGINS)
def test_center_before_squaring(m, s):
    z = np.random.default_rng(388).normal(size=1200)

    def check(v):
        x = np.column_stack((np.ones_like(v), v, v**2))
        msm.check_projection_rank(x.T @ x, ("1", "V", "V2"))

    with pytest.raises(DataError):
        check(m + s * z)
    check(s * z)


@pytest.mark.parametrize("kind", ["log", "logit", "ratio"])
@pytest.mark.parametrize(("m", "s"), UNITS)
def test_link(kind, m, s):
    from scipy.special import expit

    from cleverly.effect_modification import EffectModificationSet

    z = np.tile([-1.0, 1.0], 500)
    w = np.tile([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0], 125)
    x = np.column_stack([np.ones_like(z), m + s * z])
    x[w == 0, 1] = 0.0
    eta = 0.2 + 0.3 * z
    if kind == "ratio":
        q = np.column_stack((np.full_like(z, 0.3), 0.3 * np.exp(eta)))
        model = EffectModificationSet(("1", "x"), x, (0, 1), (1, 0), "log_ratio")
        fit = model.project(q, w)
        slope = q.sum(axis=1) * expit(eta) * expit(-eta)
        np.testing.assert_allclose(
            fit.jacobian, x.T @ ((w * slope)[:, None] * x) / w.sum(), rtol=1e-9, atol=1e-13
        )
        q[:, 1] *= np.exp(0.01 * z)
        assert abs(s * model.project(q, w).beta[1] - 0.31) < COEFFICIENT
    else:
        y = expit(eta) if kind == "logit" else np.exp(eta)
        args = (x[:, None, :], (w > 0)[:, None], y[:, None], w, kind)
        fit = msm.solve_projection(*args)
        assert not msm.solve_projection(*args, max_iter=0).converged
    assert fit.converged
    np.testing.assert_allclose(
        np.array([[1, m], [0, s]]) @ fit.beta, [0.2, 0.3], atol=COEFFICIENT, rtol=0
    )


@pytest.mark.parametrize("kind", ["difference", "logit"])
def test_public_projection(kind):
    import warnings

    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification

    r = np.random.default_rng(388)
    z, w = r.normal(size=(2, 1200))
    a = r.binomial(1, 0.5, len(z))
    y = r.binomial(1, 1 / (1 + np.exp(-(0.3 * w + 0.2 * z + a * (0.5 + 0.4 * z)))))

    def learner():
        return make_pipeline(StandardScaler(), LogisticRegression())

    for m, s in [(0, 1), *UNITS, (0, 1e8), (0, 1e-8)]:
        frame = pd.DataFrame({"Y": y, "A": a, "V": m + s * z, "W": w})
        options = (
            {"msm": msm.MSM.linear(modifiers=("V",), link="logit")}
            if kind == "logit"
            else {
                "effect_modification": EffectModification(
                    Linear(["V"]), Modifiers(["V"]), "difference"
                )
            }
        )
        with warnings.catch_warnings(record=True) as caught:
            result = (
                TMLE(
                    random_state=3,
                    simultaneous=False,
                    cross_fit=False,
                    outcome_learner=learner(),
                    treatment_learner=learner(),
                    **options,
                )
                .fit(frame, outcome="Y", treatment="A", covariates=["V", "W"])
                .single()
            )
        assert not caught
        estimates = list(result.estimates.values())
        t = np.kron(np.array([[1, m], [0, s]]), np.eye(len(estimates) // 2))
        beta = t @ np.array([e.psi for e in estimates])
        curves = np.column_stack([e.influence_curve for e in estimates]) @ t.T
        ci = s * np.array([e.ci for e in estimates[len(estimates) // 2 :]])
        status = [(e.support.label, e.inference) for e in estimates]
        if s == 1:
            base = (beta, curves, ci, status)
        np.testing.assert_allclose(beta, base[0], rtol=0, atol=1e-8)
        np.testing.assert_allclose(curves, base[1], rtol=0, atol=CURVE)
        np.testing.assert_allclose(ci, base[2], rtol=0, atol=1e-8)
        assert status == base[3] and np.isfinite(ci).all()


def test_local_weighted_refinement(monkeypatch):
    r = np.random.default_rng(5)
    z = r.normal(size=300)
    weights = (z > 0).astype(float)
    weights /= weights.mean()
    q = np.column_stack((0.3 * z, 0.2 + 0.5 * z))
    states = []
    state = msm._projection_state

    def record(*args):
        states.append(args[3].copy())
        return state(*args)

    monkeypatch.setattr(msm, "_projection_state", record)
    for origin in [0, 300]:
        x = np.stack(
            [np.column_stack((np.ones_like(z), np.full_like(z, a), origin + z)) for a in (0, 1)],
            axis=1,
        )
        assert msm._raw_rank(np.einsum("ijp,ijq->pq", x, x) / len(z))
        states.clear()
        fit = msm.solve_projection(x, np.ones_like(q), q, weights)
        assert len(states) == (3 if origin else 1)
        if not origin:
            ref = fit.beta
        else:
            transform = np.array([[1, 0, origin], [0, 1, 0], [0, 0, 1]])
            assert not msm._raw_rank(fit.jacobian)
            np.testing.assert_allclose(transform @ fit.beta, ref, atol=COEFFICIENT, rtol=0)
            assert np.max(abs(transform @ (fit.beta - states[0]))) < 2e-9


@pytest.mark.parametrize("compact", [True, False])
def test_quadrature_tiles(monkeypatch, compact):
    from cleverly.fluctuation import node_arms

    rng = np.random.default_rng(388)
    n = 701
    w = rng.uniform(0.2, 1.7, n)
    doses = np.r_[np.linspace(-1, 1, 5), np.linspace(-1, 1, 10)]
    x = doses[None, :] + (0 if compact else rng.normal(size=(n, 1)))
    h = rng.uniform(0.2, 1.7, x.shape)
    design = np.stack([np.ones_like(x), 310 + 0.5 * x], axis=2)
    q = rng.normal(size=(n, 15)) + doses**2
    q[:, 5:] += 2
    coarse = h.copy()
    coarse[:, 5:] = 0

    def block(values):
        return values[0] if compact else values

    model = msm.MSMSet(
        ("1", "dose"),
        block(design),
        block(coarse),
        tuple(range(15)),
        dose_values=tuple(doses),
        n_coarse=5,
        fine_weights=block(h[:, 5:]),
        observed_design=np.ones((n, 2)),
        observed_weights=w,
        n_rows=n,
    )
    transform = np.array([[1, 310], [0, 0.5]])
    expected = []
    for part in (slice(0, 5), slice(5, None)):
        root = np.sqrt(w[:, None] * h[:, part])
        v = np.broadcast_to(x[:, part], root.shape)
        stack = np.column_stack((root.ravel(), (root * v).ravel()))
        expected.append(np.linalg.lstsq(stack, (root * q[:, part]).ravel(), rcond=None)[0])
    for budget in (2**40, 2**17):
        monkeypatch.setattr(node_arms, "TILE_BYTES", budget)
        for predictions in (q, lambda index: q[index]):
            vectors = msm.quadrature_shift(model, predictions, w, [np.arange(n)])
            mapped = np.vstack(vectors) @ transform.T
            np.testing.assert_allclose(mapped, expected, rtol=0, atol=COEFFICIENT)
            np.testing.assert_allclose(
                mapped[1] - mapped[0], expected[1] - expected[0], rtol=0, atol=COEFFICIENT
            )


@pytest.mark.parametrize(
    ("seed", "origin", "endpoint", "limit"), [(405, 315, 0, -0.230999), (398, 305, 1, 0.072555)]
)
def test_recovered_draws(seed, origin, endpoint, limit):
    from . import test_projection_fold_rank as folds

    data = folds.frame([0]).assign(V=origin + np.random.default_rng(seed).normal(size=folds.N))
    result = folds.fit(data, cross_fit=False, n_bootstrap=60, **folds.msm(additive=True)).single()
    name = list(result.estimates)[-1]
    assert result.bootstrap.n_failed == result.bootstrap.n_unidentified == 0
    draws = result.bootstrap.draws[name]
    assert len(draws) == 60
    ci = result.contrast(lambda x: x[0], [name]).bootstrap.ci
    np.testing.assert_allclose(ci, np.quantile(draws, [0.025, 0.975]), atol=1e-10, rtol=0)
    assert abs(ci[endpoint] - limit) < 1e-6


def test_weighted_cluster_stratum():
    rng = np.random.default_rng(184)
    n = 612
    z, w = rng.normal(size=(2, n))
    a = rng.binomial(1, 0.5, n)
    y = 0.2 * w + 0.3 * z + a * (0.5 + 0.4 * z) + rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "Y": y,
            "A": a,
            "W": w,
            "S": (np.arange(n) < 12).astype(int),
            "wt": np.where(np.arange(n) % 8 == 0, 0.0, rng.uniform(0.2, 2, n)),
            "g": np.arange(n) % 17,
        }
    )
    for m, s in [(0, 1), *UNITS]:
        result = (
            TMLE(
                random_state=7,
                cross_fit=False,
                simultaneous=False,
                outcome_learner=make_pipeline(StandardScaler(), LinearRegression()),
                treatment_learner=make_pipeline(StandardScaler(), LogisticRegression()),
                msm=msm.MSM.linear(modifiers=("V",)),
            )
            .fit(
                frame.assign(V=m + s * z),
                outcome="Y",
                treatment="A",
                covariates=["V", "W", "S"],
                weights="wt",
                id="g",
                strata=["S"],
            )
            .single()
        )
        slopes = [v for k, v in result.estimates.items() if "V" in k]
        values = [v.psi * s for v in slopes]
        status = [(v.inference, v.support.label, v.supplies_inference) for v in slopes]
        if s == 1:
            ref = (values, status)
        assert status == ref[1] and any(not v.supplies_inference for v in slopes)
        np.testing.assert_allclose(values, ref[0], atol=1e-8, rtol=0)


@pytest.mark.parametrize("variance", ["refit", "jackknife"])
def test_cluster_refits(variance):
    from cleverly.estimators.serialize import dumps, loads

    from . import test_projection_fold_rank as folds
    from . import test_replicate_projection_fits as rep

    frame, design = rep.design(rep.units(), "JK1")
    z = np.random.default_rng(388).normal(size=len(frame))
    frame["V"] = z
    settings = rep.VARIANCES[variance] | {"n_folds": 5}
    replicate = design if variance == "refit" else None
    with pytest.raises(CapabilityError):
        rep.point(
            frame,
            replicate,
            **folds.msm(additive=True),
            estimands=["msm"],
            **settings,
            outcome_learner=make_pipeline(StandardScaler(), LinearRegression()),
        )
    for m, s in [(0, 1), (310, 0.5)]:

        def basis(arm, data, m=m, s=s):
            x = folds._additive(arm, data)
            x[:, 2] = m + s * x[:, 2]
            return x

        model = msm.MSM(design=basis, terms=("1", "a", "V"), design_kind="known")
        result = rep.point(frame, replicate, msm=model, estimands=["msm"], **settings)
        e = rep.named(loads(dumps(result)), "V")
        values = s * np.r_[e.psi, e.ci]
        assert np.isfinite(values).all()
        if s == 1:
            ref = values
        else:
            np.testing.assert_allclose(values, ref, atol=1e-8, rtol=0)


def test_tilt_replay():
    from cleverly.estimators.serialize import dumps, loads

    from . import test_missingness_tilt_part_g as tilt

    for m, s in [(0, 1), (310, 0.5)]:

        def design(a, frame, m=m, s=s):
            z = np.asarray(frame["W1"])
            return np.column_stack((np.ones_like(z), np.full_like(z, a), m + s * z))

        result = tilt._fit(
            msm=msm.MSM(design=design, terms=("1", "a", "V"), design_kind="known"),
            estimands=("msm",),
        )
        value = tilt._psi(result, "msm[V]", 1.0)
        assert tilt._psi(loads(dumps(result)), "msm[V]", 1.0) == value
        if s == 1:
            ref = value
        else:
            assert abs(s * value - ref) < COEFFICIENT


def test_weight_mask():
    from . import test_projection_fold_rank as folds

    data = folds.frame([0, 1]).assign(wt=1.0)
    data.loc[[0, 1], "wt"] = 0.0
    data["V"] = 310 + 0.5 * data["V"]

    def fit():
        return folds.fit(
            data, columns={"weights": "wt"}, cross_fit=False, **folds.contrast()
        ).single()

    from cleverly.data import CausalData
    from cleverly.effect_modification import EffectModificationSet

    def evaluate():
        prepared = CausalData.from_frame(
            data, outcome="Y", treatment="A", covariates=["V", "W"], weights="wt"
        )
        return EffectModificationSet.evaluate(folds.contrast()["effect_modification"], prepared)

    with pytest.raises(DataError):
        evaluate()
    with pytest.raises(DataError):
        fit()
    data.loc[0, "wt"] = 1.0
    assert evaluate().n == len(data)
    assert fit().estimates


@pytest.mark.parametrize("s", [1e12, 1e-12])
def test_public_placebo(s):
    from cleverly.estimators.serialize import dumps, loads
    from cleverly.validation.refute import refute

    result = loads(dumps(_point(0, s)))
    test = refute(result, estimand="msm[V]", tests=("placebo",), n_replicates=20, random_state=1)[
        "placebo"
    ]
    assert test.passed is None
    assert len(test.values) == 20


def test_constant_design():
    from . import test_projection_fold_rank as folds

    result = folds.fit(folds.frame([0]), cross_fit=False, msm=msm.MSM.linear()).single()
    means = msm.working_model_means(result)
    assert np.isfinite(means.estimate).all()
    design = result.nuisance.msm.design
    design[0, 0, 0] = np.nextafter(design[0, 0, 0], 0.0)
    np.testing.assert_allclose(msm.working_model_means(result).estimate, means.estimate, rtol=1e-14)


def test_rescued_contrast_and_replay(tmp_path):
    import cleverly

    from . import test_projection_deciding_outputs as plots

    result = _point(310, 0.5)
    path = tmp_path / "fit.pkl"
    result.save(path)
    saved = cleverly.load(path)
    names = ["msm[a]", "msm[a:V]"]
    loading = np.array([1.0, 310.0])
    for x in (result, saved):
        contrast = x.contrast(lambda b: b @ loading, names, gradient=lambda _: loading)
        curve = sum(
            a * x.estimates[name].influence_curve for a, name in zip(loading, names, strict=True)
        )
        np.testing.assert_allclose(contrast.influence_curve, curve, atol=CURVE, rtol=0)
        assert contrast.variance == pytest.approx(loading @ x.covariance(names) @ loading, rel=1e-8)
        fitted = x.diagnostics.truncation_curve(bounds=[x.config.g_bounds])
        assert (fitted["delta_from_fitted"] == 0).all()
        assert np.isfinite(contrast.ci).all()
        assert plots._drawn(plots.forest(x), plots._core.GID_INTERVAL) == len(x.estimates)


def test_constant_outcomes():
    from . import test_projection_fold_rank as folds

    frame = folds.frame(np.arange(150)).assign(V=lambda f: 310 + 0.5 * f.V)
    with pytest.raises(DataError):
        folds.fit(frame.assign(Y=1.0), cross_fit=False, q_bounds=None, **folds.contrast())
    statuses = []
    for x in (frame.assign(V=lambda f: (f.V - 310) / 0.5), frame):
        fit = folds.fit(x.assign(Y=5.0), cross_fit=False, **folds.contrast()).single()
        statuses.append([(e.inference, e.supplies_inference) for e in fit.estimates.values()])
    assert statuses[1] == statuses[0]
    assert all(not supplied for _, supplied in statuses[0])


def test_weighted_operator():
    from cleverly.validation.refute import _zero_projection_row

    rng = np.random.default_rng(388)
    n = 80
    z = rng.normal(size=n)
    x = np.stack([np.column_stack((np.ones(n), np.full(n, a), z, a * z)) for a in (0, 1)], axis=1)
    weights = rng.uniform(0.2, 2.0, (n, 1)) * np.array([0.3, 1.7])
    weights[::9] = 0.0
    for interaction in (False, True):
        if interaction:
            weights[:, 1] *= np.exp(z)
        root = np.sqrt(weights).reshape(-1, 1)
        direct = np.linalg.lstsq(
            root * x.reshape(-1, 4), root * np.repeat(np.eye(n), 2, axis=0), rcond=None
        )[0]
        for s in (1.0, 1e-12, 1e12):
            design = x * [1, 1, s, s]
            gram = np.einsum("ij,ijp,ijq->pq", weights, design, design)
            rows = np.einsum("ij,ijp->pi", weights, design)
            for j in range(4):
                assert _zero_projection_row(gram, design, weights, [rows], j) == (
                    np.max(abs(direct[j])) < 1e-12
                )
