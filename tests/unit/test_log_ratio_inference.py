"""Log ratio inference under a declared assignment law."""

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigvalsh
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

import cleverly.effect_curves as ec
import cleverly.targets.base as tb
from cleverly import CausalStudy, ConditionalContrast, PointTreatment, ReplicateDesign
from cleverly.bases import Linear, Modifiers
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import DataError
from cleverly.inference import _projection_leverage as pl
from cleverly.inference import influence as inf

x = np.array([0.1, 1.0, 3.0])
s = np.r_[-x, x]
e = expit(2 * s)
h = np.cross(x * (expit(2 * x) - 0.5), np.ones(3))
q = np.c_[1 - e, e] * 0.5
wrong = q * (1 + 0.84 * np.tile(h / h.max(), 2))[:, None]


class Fixed(ClassifierMixin, BaseEstimator):
    def fit(self, X, y, **kw):
        self.classes_ = np.arange(2)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)[:, ::-1]
        i = np.abs(X[:, 0, None] - s).argmin(1)
        assert np.all(s[i] == X[:, 0])
        p = wrong[i, X[:, 1].astype(int)]
        return np.c_[1 - p, p]


def stacked_derivative(v, p, y, u, proj):
    """Differentiate the projection and every targeting equation jointly on 24 atoms."""
    X = np.c_[np.ones(6), v]
    g = np.c_[1 - p, p]
    P = g[:, :, None] * np.stack([1 - y, y], 2) / 6
    b = least_squares(
        lambda b: X.T @ (expit(X @ b) * y.sum(1) - y[:, 1]), np.zeros(2), gtol=1e-14
    ).x

    def design(b):
        e = expit(X @ b)
        R, T = e[:, None] * X, (e - 1)[:, None] * X
        if not proj:
            R = np.c_[np.ones(6), np.zeros(6), np.logaddexp(0, v), R]
            T = np.c_[np.zeros(6), np.ones(6), np.logaddexp(0, -v), T]
        return np.stack([R, T], 1) / g[:, :, None]

    H = design(b)
    _, d, V = np.linalg.svd(H.reshape(12, -1), full_matrices=False)
    M = V.T / d

    def targ(b, h):
        return expit(logit(u) + (design(b) @ M) @ h)

    h = least_squares(
        lambda h: (g * (targ(b, h) - y)).ravel() @ (H @ M).reshape(12, -1),
        np.zeros(len(d)),
        gtol=1e-14,
    ).x
    z = targ(b, h)

    def stack(a):
        b = a[:2]
        z = targ(b, a[2:])
        plug = X * (z.sum(1) * expit(X @ b) - z[:, 1])[:, None]
        return np.concatenate(
            [
                np.broadcast_to(plug[:, None, None, :], (6, 2, 2, 2)),
                (design(b) @ M)[:, :, None, :] * (z[:, :, None, None] - np.arange(2)[:, None]),
            ],
            3,
        ).reshape(24, -1)

    a = np.r_[b, h]
    assert np.max(abs(P.ravel() @ stack(a))) < 1e-8
    L = approx_derivative(lambda a: P.ravel() @ stack(a), a)

    return -np.linalg.solve(L, stack(a).T)[:2].T, P.ravel(), z


@pytest.mark.usefixtures("first_order_projection")
@pytest.mark.parametrize("proj", [True, False])
def test_stacked_derivative(proj):
    diff, mass, z = stacked_derivative(s, np.full(6, 0.5), q, wrong, proj)
    i, a, y = np.indices((6, 2, 2)).reshape(3, -1)
    frame = pd.DataFrame({"S": s[i], "A": a, "Y": y, "p0": 0.5, "p1": 0.5, "w": 24 * mass})
    fit = estimate(frame, proj, Fixed(), weights="w", mechanism_law="target")
    rows = list(fit.estimates.values()) if proj else [v for _, _, v in fit.rows()][1:]
    actual = np.column_stack([row.influence_curve for row in rows])
    expected = 24 * mass[:, None] * diff
    old_ratio = np.sum(s * s * e * (1 - e) * 0.5) / np.sum(s * s * e * (1 - e) * z.sum(1))
    assert 1 - old_ratio > 0.35
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.cov(actual.T), np.cov(expected.T), rtol=1e-6, atol=1e-8)


def estimate(frame, proj, learner, **roles):
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("S",),
            treatment_probabilities={0: "p0", 1: "p1"},
            **roles,
        ),
    )
    m = Modifiers(["S"])
    opts = {"outcome_learner": learner, "cross_fit": False, "random_state": 392}
    if proj:
        return study.identify(
            ConditionalContrast(m, scale="log_ratio", model=Linear(["S"]))
        ).estimate(**opts)
    return study.identify(ConditionalContrast(m)).assess_score(
        "S", computed_from=["S"], score_kind="external", scale="log_ratio", **opts
    )


@pytest.mark.parametrize(
    ("t", "k"), [(0.500001, 1), (0.5, 1), (0.499999, 0.5), (-3, 0.125), (-100, 1 / 256)]
)
@pytest.mark.parametrize("basis", [np.eye(2), np.diag([1, 1e-10]), np.array([[1, 3], [0, -2]])])
def test_pencil(t, k, basis):
    X = np.c_[np.ones(5), [-1, -1, 1, 1, 100]] @ basis
    w = np.array([1.0, 1, 1, 1, 0])
    B = 0.25 * basis.T @ basis
    D = np.array([1, 1, t, t, -1e20])
    expected = sum(
        (1 - k + k * d) * np.outer(row, row) / 16 for row, d in zip(X[:4], D[:4], strict=True)
    )
    J = inf._ratio_jacobian(B, X, np.full(5, 0.5), w, D)
    np.testing.assert_allclose(J, expected, rtol=1e-12, atol=1e-34)


def test_floor_and_invalid_inputs(monkeypatch):
    def one(w, d, b=1.0):
        return inf._ratio_jacobian(
            np.array([[b]]), np.ones((2, 1)), np.full(2, 0.5), np.array(w), np.array(d)
        )

    for w in ([1.0, 0], [1.0, 1e-24]):
        assert one(w, [1, 1])[0, 0] == 1
    assert one([1.0, 0], [8, np.nan])[0, 0] == 2
    for w, d, b in [
        ([0, 0], 1, 1),
        ([1, -1], 1, 1),
        ([1, 1], np.inf, 1),
        ([1, 1], 1, 0),
        ([1, 1], 1, np.nan),
    ]:
        with pytest.raises(DataError, match="positive log-ratio"):
            one(w, [d, d], b)
    with pytest.raises(DataError, match="positive log-ratio"):
        inf._ratio_jacobian(np.ones((2, 2)), np.eye(2), np.ones(2), np.ones(2), np.ones(2))
    monkeypatch.setattr(inf, "eigvalsh", lambda *args: np.array([np.nan]))
    with pytest.raises(DataError, match="positive log-ratio"):
        one([1, 1], [1, 1])


def studyfit(d, proj, roles, options, scale="log_ratio", pair=None, compare=False, known=True):
    if known:
        roles = {
            "treatment_probabilities": {a: f"p{a}" for a in range(3 if "p2" in d else 2)}
        } | roles
    adj = ("S", "V") if "V" in d else ("S",)
    study = CausalStudy(
        d, design=PointTreatment(outcome="Y", treatment="A", adjustment=adj, **roles)
    )
    m = Modifiers(["S"])
    opts = {
        "outcome_learner": LogisticRegression(),
        "cross_fit": False,
        "random_state": 392,
        "treatment_learner": LogisticRegression(),
    } | options
    what = {} if pair is None else {"treatment": pair[0], "reference": pair[1]}
    obj = study.identify(
        ConditionalContrast(m, scale=scale, **what, **({"model": Linear(["S"])} if proj else {}))
    )
    if proj:
        return obj.estimate(**opts)
    comp = {"compare": "T", "compare_computed_from": ["S"]} if compare else {}
    return obj.assess_score("S", computed_from=["S"], score_kind="external", **comp, **opts)


def rows(z, proj):
    return list(z.estimates.values()) if proj else [b for _, _, b in z.rows()]


def sample(i, n=600):
    rng = np.random.default_rng([392, i, 1])
    v = rng.normal(size=n)
    a = rng.integers(2, size=n)
    return pd.DataFrame(
        {
            "S": v,
            "A": a,
            "Y": rng.binomial(1, expit(-0.5 + 0.2 * v + a * (0.4 + 0.3 * v))),
            "p0": 0.5,
            "p1": 0.5,
        }
    )


def scope(seed, n):
    rng = np.random.default_rng(seed)
    i = rng.integers(6, size=n)
    a = rng.integers(2, size=n)
    return pd.DataFrame({"S": s[i], "A": a, "Y": rng.binomial(1, q[i, a]), "p0": 0.5, "p1": 0.5})


def event():
    rng = np.random.default_rng([392, 17, 18])
    v = rng.normal(size=200)
    a = rng.integers(2, size=200)
    return pd.DataFrame(
        {
            "S": v,
            "A": a,
            "Y": rng.binomial(1, expit(-2.5 + 0.5 * v + a * (0.2 - 0.6 * v))),
            "p0": 0.5,
            "p1": 0.5,
        }
    )


def varying():
    d = sample(2)
    d["p1"] = expit(0.4 * d.S)
    d["p0"] = 1 - d.p1
    d["A"] = np.random.default_rng(392).binomial(1, d.p1)
    d["Y"] = np.random.default_rng(3921).binomial(
        1, expit(-0.5 + 0.2 * d.S + d.A * (0.4 + 0.3 * d.S))
    )
    return d


@pytest.fixture
def matrices(monkeypatch):
    calls = []
    actual = inf._ratio_jacobian

    def capture(B, X, prob, w, D):
        J = actual(B, X, prob, w, D)
        signed = sum(
            wi * di * pi * (1 - pi) * np.outer(row, row)
            for wi, di, pi, row in zip(w, D, prob, X, strict=True)
            if wi > 0
        ) / sum(w)
        minimum = eigvalsh(signed, B)[0]
        safe = [
            2.0**-j
            for j in range(80)
            if 1 + 2.0**-j * (minimum - 1) >= np.sqrt(sum(w * w)) / sum(w)
        ]
        k = max(safe)
        np.testing.assert_allclose(J, B + k * (signed - B), rtol=1e-7, atol=1e-12)
        calls.append((J, B, X, prob, w, D, minimum, k))
        return J

    monkeypatch.setattr(inf, "_ratio_jacobian", capture)
    return calls


def test_negative_totals(matrices):
    fit = studyfit(scope(5135, 40), True, {}, {"outcome_learner": Fixed()})
    J, _, _, _, _, D, m, k = matrices[0]
    assert m == pytest.approx(-0.17616, abs=0.002) and k == 0.5
    assert sum(D < 0) == 10 and np.linalg.eigvalsh(J).min() > 0
    assert not rows(fit, True)[1].supplies_inference


@pytest.mark.parametrize("proj", [True, False])
def test_withheld_after_reload(proj, matrices):
    from cleverly.inference.results import smooth_contrast

    z = studyfit(event(), proj, {}, {})
    if proj:
        z = loads(dumps(z))
        contrast = z.contrast(lambda p: p[-1], list(z.estimates))
    else:
        contrast = smooth_contrast(z.estimates, lambda p: p[-1], list(z.estimates)[-2:], n=200)
    slope = rows(z, proj)[-1]
    assert slope.deciding[0].silent_share > 0.92
    assert slope.inference == "few_deciding_units_plugin"
    assert not contrast.supplies_inference and len(matrices) == 1


@pytest.mark.parametrize("proj", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "estimated",
        "difference",
        "sample",
        "missing",
        "target",
        "constant",
        "observed",
        "third",
        "swap",
        "one_step",
        "linear",
        "cluster",
    ],
)
def test_dispatch(proj, case, matrices):
    d = varying()
    roles = {}
    opts = {}
    kw = {}
    if case == "estimated":
        kw["known"] = False
    if case == "difference":
        kw["scale"] = "difference"
    if case in ("sample", "target", "constant"):
        d["w"] = 1 if case == "constant" else np.where(d.index % 5, 1 + expit(d.S), 0)
        roles.update(weights="w", mechanism_law="target" if case == "target" else "sample")
    if case in ("missing", "observed"):
        d["M"] = 1 if case == "observed" else (d.index % 6 != 0).astype(int)
        d["Y"] = d.Y.where(d.M == 1)
        roles["missingness"] = "M"
        if case == "missing":
            opts["missingness_learner"] = LogisticRegression()
    if case == "third":
        d = d.assign(
            p0=0.3,
            p1=0.4,
            p2=0.3,
            A=np.random.default_rng(382).choice(3, len(d), p=[0.3, 0.4, 0.3]),
        )
        kw["pair"] = (2, 0)
    if case == "swap":
        kw["pair"] = (0, 1)
    if case == "one_step":
        opts["targeting"] = "one_step"
    if case == "linear":
        d = sample(2, 1200)
        d["p1"] = expit(0.4 * d.S)
        d["p0"] = 1 - d.p1
        opts["fluctuation"] = "linear"
    if case == "cluster":
        d["C"] = d.index // 10
        roles["cluster"] = "C"
    z = studyfit(d, proj, roles, opts, **kw)
    assert len(matrices) == int(case not in ("estimated", "difference", "sample", "missing"))
    slope = rows(z, proj)[-1]
    assert slope.supplies_inference
    if case == "cluster":
        sums = np.asarray(slope.influence_curve).reshape(60, 10).sum(1)
        assert slope.std_error == pytest.approx(np.std(sums, ddof=1) * np.sqrt(60) / 600)


@pytest.mark.parametrize(
    ("case", "count"), [("strata", 3), ("fold", 6), ("stack", 1), ("repeat", 8)]
)
def test_slice_divisors(case, count, monkeypatch, matrices):
    d = sample(2, 1200)
    d["p1"] = expit(0.4 * d.S)
    d["p0"] = 1 - d.p1
    d["w"] = np.where(d.index % 6, 0.5 + expit(d.S), 0)
    d["C"] = d.index // 4
    roles = {"weights": "w", "mechanism_law": "target", "cluster": "C"}
    opts = {"cross_fit": True, "n_folds": 5}
    if case == "fold":
        opts["targeting_scheme"] = "fold"
    if case == "strata":
        d["V"] = d.index % 2
        roles["strata"] = ("V",)
    if case == "repeat":
        opts.update(repeats=2, n_bootstrap=3)
    actual = tb.effect_modification_coefficients

    def check_slice(y, targeted, submodel, model, w, scaler, *args, **kwargs):
        X = model.design
        raw = d.set_index("S").loc[X[:, 1]]
        g = np.where(raw.A, raw.p1, raw.p0)
        inv = np.where(raw.w > 0, 1 / g, 0)
        np.testing.assert_allclose(kwargs["ratio_inverse"], inv)
        result = actual(y, targeted, submodel, model, w, scaler, *args, **kwargs)
        total = sum(targeted.arms.values()) + inv * (raw.Y.to_numpy() - targeted.observed)
        np.testing.assert_allclose(matrices[-1][5], total, atol=1e-12)
        return result

    monkeypatch.setattr(tb, "effect_modification_coefficients", check_slice)
    fit = studyfit(d, True, roles, opts)
    assert len(matrices) == count
    if case == "fold":
        assert [sum(c[4] == 0) for c in matrices] == [200, 36, 37, 46, 39, 42]
        assert rows(fit, True)[1].std_error == pytest.approx(0.09887314, rel=1e-4)
    if case == "repeat":
        again = studyfit(d, True, roles, opts)
        np.testing.assert_array_equal(fit.covariance(), again.covariance())
        for a, b in zip(matrices[:count], matrices[count:], strict=True):
            np.testing.assert_array_equal(a[0], b[0])


@pytest.mark.parametrize("proj", [True, False])
@pytest.mark.parametrize("replicate", [True, False])
def test_joint_maps(proj, replicate, monkeypatch, matrices):
    d = varying()
    d["T"] = np.sin(d.S)
    roles = {}
    if replicate:
        names = tuple(f"r{i}" for i in range(20))
        d = d.assign(
            w=1.0, **{n: np.where(d.index // 30 == i, 0.0, 20 / 19) for i, n in enumerate(names)}
        )
        roles.update(weights="w", mechanism_law="target", replicates=ReplicateDesign(names, "JK1"))
    checks = []

    def joint(pieces, J, n, **settings):
        expected = np.eye(len(J))
        for i, (matrix, B, X, _prob, w, _D, *_) in enumerate(matrices):
            own = slice(None) if proj else slice(1 + 3 * i, 3 + 3 * i)
            expected[own, own] = matrix
            assert np.max(abs(matrix - B)) > 1e-7
            plug = pieces[i + 1]
            # Local pulls still come from the fitted equations.
            np.testing.assert_allclose(
                X.T @ ((w * plug.pull[:, 0])[:, None] * X) / w.sum(), B, atol=1e-12
            )
            assert abs(matrix[0, 1]) > 1e-5 and np.max(abs(plug.residual)) > 1e-4
            if proj:
                np.testing.assert_allclose(pieces[0].metric, matrix)
        np.testing.assert_allclose(J, expected)
        # Solve in score coordinates before mapping to coefficient coordinates.
        linear = pl._linear_correct(pieces, np.eye(len(J)), n, **settings)
        mapped = linear.mapped(np.linalg.solve(expected, np.eye(len(J))))
        raw = pl.first_order_curve(pieces, np.eye(len(J)), n, None)
        first = np.linalg.solve(expected, raw.T).T
        assert np.max(abs(first - mapped.curve)) > 1e-5
        corrected = pl.correct(pieces, J, n, **settings)
        ref = pl._guard_curve(
            linear, raw, settings["cluster"], settings["centring"], settings["replicates"]
        ).mapped(np.linalg.inv(expected))
        direction = np.arange(1, len(J) + 1, dtype=float)[:, None]
        for units, source in [
            (corrected.design.units, linear.design.units),
            (corrected.design.rows, linear.design.rows),
        ]:
            np.testing.assert_allclose(
                units.quadratic(direction.T),
                source.quadratic(np.linalg.solve(expected.T, direction).T),
                atol=1e-8,
            )
        np.testing.assert_allclose(corrected.curve, ref.curve, atol=1e-8, rtol=1e-6)
        checks.append(True)
        return corrected

    monkeypatch.setattr(inf if proj else ec, "correct", joint)
    z = studyfit(d, proj, roles, {}, compare=not proj)
    assert checks and len(matrices) == (1 if proj else 2)
    values = rows(z, proj)
    if not proj:
        assert values[-1].std_error > 0
        np.testing.assert_allclose(
            values[0].influence_curve - values[3].influence_curve,
            values[-1].influence_curve,
            atol=1e-12,
        )
    if replicate:
        for est in values:
            curve = np.asarray(est.influence_curve)
            delta = (d[list(names)].to_numpy().T - 1) @ (curve - curve.mean()) / len(d)
            assert est.std_error == pytest.approx(
                np.linalg.norm(delta) * np.sqrt(19 / 20), rel=1e-6
            )


@pytest.mark.parametrize("third", [False, True])
def test_raw_moment(third, monkeypatch, matrices):
    d = varying()
    pair = (1, 0)
    if third:
        d = d.assign(
            p0=0.3,
            p1=0.4,
            p2=0.3,
            A=np.random.default_rng(382).choice(3, len(d), p=[0.3, 0.4, 0.3]),
        )
        pair = (2, 0)
    d["w"] = np.where(d.index % 5, 1 + expit(d.S), 0)
    g = d[[f"p{i}" for i in range(max(pair) + 1)]].to_numpy()[d.index, d.A]
    actual = tb.effect_modification_coefficients
    direct_curves = []

    def check_fit(y, targeted, submodel, model, w, scaler, *args, **kwargs):
        q1, q0 = (targeted.arms[i] for i in pair)
        res = d.Y.to_numpy() - targeted.observed
        assert res.min() < 0 < res.max()
        D1 = q1 + (d.A.to_numpy() == pair[0]) * res / g
        D0 = q0 + (d.A.to_numpy() == pair[1]) * res / g
        result = actual(y, targeted, submodel, model, w, scaler, *args, **kwargs)
        J, _, X, p, *_ = matrices[-1]
        total = D1 + D0
        expected = X.T @ ((w * total * p * (1 - p))[:, None] * X) / sum(w)
        np.testing.assert_allclose(J, expected, atol=1e-12)
        moment = (w * (total * p - D1))[:, None] * X
        direct = -np.linalg.solve(expected, moment.T).T
        direct_curves.append(direct)
        assert abs(np.cov(direct.T)[0, 1]) > 1e-4
        return result

    original = inf._corrected_coefficients

    def check_first(beta, first, offset, pieces, J, *args, **kwargs):
        direct_curves.append(first)
        U = sum(
            (item.design[:, 0, :] * item.score * item.residual) @ item.loading.T for item in pieces
        )
        expected = np.linalg.solve(J, U.T).T
        np.testing.assert_allclose(first, expected, atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(np.cov(first.T), np.cov(expected.T), atol=1e-8, rtol=1e-6)
        return original(beta, first, offset, pieces, J, *args, **kwargs)

    monkeypatch.setattr(tb, "effect_modification_coefficients", check_fit)
    monkeypatch.setattr(inf, "_corrected_coefficients", check_first)
    fit = studyfit(d, True, {"weights": "w", "mechanism_law": "target"}, {}, pair=pair)
    np.testing.assert_allclose(*direct_curves, rtol=1e-6, atol=1e-8)
    final = fit.fluctuations["effect_modification_ratio"].targeted
    final_total = (
        sum(final.arms[i] for i in pair)
        + (d.Y.to_numpy() - final.observed) * np.isin(d.A, pair) / g
    )
    keep = d.w.to_numpy() > 0
    np.testing.assert_allclose(matrices[0][5][keep], final_total[keep], atol=1e-12)
    assert len(matrices) == 1


@pytest.mark.parametrize("bootstrap", [0, 3])
@pytest.mark.parametrize("design", ["cluster", "weighted_strata", "missing"])
def test_memory(bootstrap, design, monkeypatch):
    from dataclasses import replace

    from cleverly.estimators import _memory

    seen = []
    predict = _memory.predict

    def observe(counts):
        result = predict(counts)
        seen.append(result)
        return result

    monkeypatch.setattr(_memory, "predict", observe)
    d = varying()
    d["C"] = np.floor(np.sqrt(d.index * 10))
    opts = {"n_bootstrap": bootstrap} if bootstrap else {}

    roles = {"cluster": "C"}
    if design == "weighted_strata":
        d = d.assign(w=np.where(d.index % 5, 1 + expit(d.S), 0), V=d.index % 2)
        roles.update(weights="w", mechanism_law="target", strata=("V",))
    if design == "missing":
        d = d.assign(M=(d.index % 6 != 0).astype(int), Y=d.Y.where(d.index % 6 != 0))
        roles["missingness"] = "M"
        opts["missingness_learner"] = LogisticRegression()

    def run(**extra):
        return studyfit(d, True, roles, opts | extra)

    run()
    result = seen[0]
    spec = result.counts.projection
    assert spec.declared_ratio == (design != "missing")
    n = spec.resampled_rows if bootstrap else len(d)
    old = replace(spec, declared_ratio=False)
    delta = spec.workspace(n, 2, resampled=bool(bootstrap)) - old.workspace(
        n, 2, resampled=bool(bootstrap)
    )
    assert delta == (8 * (12 * n + 48 + 6 * n + 4 * n) if design != "missing" else 0)
    with pytest.raises(_memory.PointMemoryError):
        run(max_memory_bytes=result.predicted - 1)
    run(max_memory_bytes=result.predicted)


def test_zero_design():
    X = np.array([[1.0], [0.0], [1.0]])
    J = inf._ratio_jacobian(
        np.array([[1 / 6]]), X, np.full(3, 0.5), np.ones(3), np.array([2.0, -100.0, 2.0])
    )
    assert J[0, 0] == pytest.approx(1 / 3)


def test_paired_guard(monkeypatch, matrices):
    """Force excess in the paired direction after correction and before the common guard."""
    from dataclasses import replace

    actual = pl._linear_correct
    seen = []

    def amplify(pieces, J, n, **kw):
        result = actual(pieces, J, n, **kw)
        if len(J) != 7:
            return result
        y = result.curve.copy()
        y[:, -1] += 1000 * np.cos(np.arange(n))
        raw = pl.first_order_curve(pieces, J, n, None)
        b = np.cov(y.T) / n
        fraction = pl._guard_fraction(b, np.cov(raw.T) / n, result.design.units.total() / n**2)
        assert fraction < 1
        seen.append(fraction * y + (1 - fraction) * np.sqrt(pl._BENCHMARK) * raw)
        return pl.Corrected(y, replace(result.design, variance=b))

    monkeypatch.setattr(pl, "_linear_correct", amplify)
    d = varying()
    z = studyfit(d.assign(T=np.sin(d.S)), False, {}, {}, compare=True)
    assert len(matrices) == 2
    assert len(seen) == 1
    estimates = rows(z, False)
    np.testing.assert_allclose(estimates[0].influence_curve, seen[0][:, 0], atol=1e-8)
    assert np.linalg.norm(estimates[-1].influence_curve) > 0


@pytest.mark.parametrize("case", ["constant", "empty", "onearm", "rare"])
def test_cells(case, matrices):
    d = varying()
    opts = {}
    if case == "onearm":
        d = d.assign(Y=np.where(d.A, 1, d.Y))
    elif case == "rare":
        d = sample(5)
        d = d.assign(S=(d.index < 3).astype(float), V=d.S)
        opts = {"cross_fit": True, "n_folds": 5, "targeting_scheme": "fold"}
    else:
        d["S"] = (d.S > 1).astype(float)
        if case == "empty":
            d["A"] = np.where(d.S, 0, d.A)
        else:
            d["Y"] = np.where((d.S == 1) & (d.A == 1), 1, d.Y)
    z = studyfit(d, True, {}, opts)
    assert len(matrices) == (3 if case == "rare" else 1)
    assert rows(z, True)[1].inference == {
        "empty": "few_deciding_units_plugin",
        "rare": "separated_score_plugin",
    }.get(case, "constant_arm_cell_plugin")


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("stratified", [False, True])
def test_saved_and_bootstrap(missing, stratified, matrices):
    d = varying()
    d = d.assign(C=d.index // 10, w=np.where(d.index % 5, 1 + expit(d.S), 0))
    roles = {"cluster": "C", "weights": "w", "mechanism_law": "target"}
    opts = {"n_bootstrap": 3}
    if stratified:
        d["V"] = d.index % 2
        roles["strata"] = ("V",)
    if missing:
        d = d.assign(M=(d.index % 6 != 0).astype(int), Y=d.Y.where(d.index % 6 != 0))
        roles["missingness"] = "M"
        opts["missingness_learner"] = LogisticRegression()
    fit = studyfit(d, True, roles, opts)
    saved = dumps(fit)
    loaded = loads(saved)
    np.testing.assert_array_equal(loaded.covariance(), fit.covariance())
    assert len(matrices) == (0 if missing else 4 * (3 if stratified else 1))


def test_retarget(matrices):
    from cleverly.effect_modification import EffectModification
    from cleverly.estimators import TMLE

    d = varying()
    spec = EffectModification(Linear(["S"]), Modifiers(["S"]), "log_ratio")
    m = TMLE(
        effect_modification=spec,
        outcome_learner=LogisticRegression(),
        cross_fit=False,
        random_state=392,
    )
    z = m.fit(
        d, outcome="Y", treatment="A", covariates=["S"], treatment_probabilities={0: "p0", 1: "p1"}
    ).single()
    assert len(matrices) == 1
    for bounds in (None, (0.4, 0.6)):
        m.retarget(z.data, z.nuisance, estimands=("log_crr_projection",), g_bounds=bounds)
        assert len(matrices) == 2
    np.testing.assert_array_equal(matrices[0][0], matrices[1][0])


def test_fold_with_no_mass(matrices):
    from tests.unit import test_projection_fold_rank as fold

    data = fold.missing_fold().assign(wt=1.0, p0=0.5, p1=0.5)
    data.loc[fold.FOLDS[1], "wt"] = 0.0
    result = fold.fit(
        data,
        columns={
            "weights": "wt",
            "mechanism_law": "target",
            "treatment_probabilities": {0: "p0", 1: "p1"},
        },
        targeting_scheme="fold",
        **fold.contrast("log_ratio"),
    ).single()
    assert not result.cv_targeting.fold_estimates
    assert len(matrices) == 4
    assert len(matrices[0][4]) == len(data)
    assert all(np.all(c[4] > 0) for c in matrices[1:])
    with pytest.warns(UserWarning, match="validation fold 1 holds no row of positive weight"):
        result.estimator.retarget(
            result.data, result.nuisance, estimands=tuple(result.config.estimands)
        )
    assert len(matrices) == 8


@pytest.mark.parametrize("proj", [True, False])
def test_bound_on_zero_weight_still_refuses(proj, matrices):
    from cleverly.exceptions import CapabilityError

    d = varying().assign(w=1.0, p0=0.5, p1=0.5)
    d.loc[0, ["w", "p0", "p1"]] = [0.0, 0.05, 0.95]
    with pytest.raises(CapabilityError, match="outside the truncation bounds"):
        studyfit(d, proj, {"weights": "w", "mechanism_law": "target"}, {"g_bounds": (0.4, 0.6)})
    assert not matrices
