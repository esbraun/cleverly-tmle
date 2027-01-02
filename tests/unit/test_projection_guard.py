"""Joint variance protection on fitted residuals and explicit reporting maps."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from cleverly.inference import _projection_leverage as L
from cleverly.inference.influence import ClusterReference
from tests.unit.test_replicate_projection_leverage import replicates

K = 2 + np.sqrt(2)


def test_mapped_refit_reads_the_guarded_replicate_covariance_once():
    piece, jac, kw = _attack("JK1")
    n = len(piece.fold)
    raw = L.first_order_curve([piece], jac, n, None)
    record = L.correct([piece], jac, n, **kw)
    rows = np.array([[1.0, -3.0], [0.0, 2.0]])
    mapped = record.mapped(rows)
    assert mapped.design is record.design
    rw = kw["replicates"]
    for kept in (
        mapped.keeping(raw @ rows.T, rw),
        record.keeping(raw, rw).mapped(rows),
    ):
        np.testing.assert_array_equal(kept.curve, raw @ rows.T)
        parts = [kept.coefficient(i, kept.curve[:, i])["deciding"][0] for i in range(2)]
        joint = L.combine([(1.0, parts[0]), (0.5, parts[1])])
        c = joint.coefficients
        np.testing.assert_array_equal(c, [1.0, -2.0])
        expected = _report(record.curve @ c[:, None], kw)
        assert c @ joint.design.linearized @ c == pytest.approx(np.sum(expected**2))


def test_disjoint_coefficient_pays_for_joint_protection():
    x = np.zeros((8, 2))
    x[:4, 0] = [15, 1, 1, 1]
    x[4:, 1] = 1
    gram = x.T @ x
    residual = np.eye(8) - x @ np.linalg.solve(gram, x.T)
    ones = np.ones((8, 1))
    squares = []
    for signs in product([-1, 1], repeat=8):
        piece = L.ScorePiece(
            x[:, None, :],
            ones,
            ones,
            (residual @ signs)[:, None],
            L.PooledCovariance(np.eye(1)),
            np.eye(2),
        )
        result = L.correct([piece], gram / 8, 8)
        squares.append(result.curve[:, 1] @ result.curve[:, 1] / 64)
    assert np.mean(squares) == pytest.approx(0.3074438, abs=1e-7)
    assert result.design.deciding_dfs(np.eye(2))[1] == pytest.approx(3)


def test_all_directions_on_the_common_range():
    eye = np.eye(2)
    zero = 0 * eye
    fraction = L._guard_fraction
    assert fraction((K + 1 - 1e-7) * eye, eye, eye) == 1
    assert fraction((K + 1 + 1e-7) * eye, eye, eye) < 1
    assert fraction(zero, zero, zero) == 1
    assert fraction(eye, zero, np.diag([0.0, 1.0])) < 2e-12
    assert fraction(eye, zero, np.diag([0.25, 0.0]) + np.diag([0.0, 0.5])) == pytest.approx(0.25)
    for basis in (
        eye,
        np.array([[1.0, 1.0], [-1.0, 1.0]]) @ np.diag([1e-4, 1e3]),
        np.c_[eye, eye[:, 0]],
    ):
        assert fraction(
            *(basis.T @ m @ basis for m in (np.full((2, 2), 3.0), eye, eye))
        ) == pytest.approx(1 / (6 - K), abs=1e-11)


def _attack(kind):
    rng = np.random.default_rng(380)
    psu = np.repeat(np.arange(40), 6)
    n = len(psu)
    z = np.arange(n) if kind == "row" else psu
    fold = np.arange(n) % 2 if kind == "crossed" else np.zeros(n, dtype=int)
    w = np.where(psu == 39, 0.0, rng.uniform(0.5, 1.5, n))
    rw = None
    if kind not in ("row", "cluster", "crossed"):
        w = np.ones(n)
        rw = replicates(kind, psu)
        if kind == "bootstrap":
            scales = np.linspace(0.5, 1.5, len(rw.rscales)) * rw.rscales
            scales[0] = 0
            rw = replace(
                rw,
                multipliers=rw.multipliers * rng.uniform(0.99, 1.01, rw.multipliers.shape),
                rscales=scales,
                mse=False,
            )
    x = np.column_stack((np.ones(n), np.where(z == 3, 1.0, 0.01 * rng.standard_normal(n))))
    y = rng.normal(size=n)
    s = np.where(z == 3, 1.0, 0.002)
    for b in np.unique(fold):
        at = fold == b
        h = x[at]
        y[at] -= (
            h @ np.linalg.lstsq(h * np.sqrt(w[at, None]), y[at] * np.sqrt(w[at]), rcond=None)[0]
        )
    piece = L.ScorePiece(
        x[:, None, :],
        w[:, None],
        np.ones((n, 1)),
        y[:, None],
        L.PooledCovariance(np.eye(1), s[:, None]),
        np.eye(2),
        fold=fold,
    )
    jac = x.T @ (x * w[:, None]) / n
    kw = {
        "cluster": None if kind == "row" else psu,
        "centring": None if kind == "row" else w,
        "replicates": rw,
    }
    return piece, jac, kw


def _report(curve, kw):
    n = len(curve)
    rw = kw["replicates"]
    if rw is not None:
        totals = rw.multipliers.T @ curve / n
        centre = curve.mean(0) if rw.mse else totals[rw.rscales > 0].mean(0)
        return (totals - centre) * np.sqrt(rw.scale * rw.rscales[:, None])
    if kw["cluster"] is None:
        return (curve - curve.mean(0)) / np.sqrt(n * (n - 1))
    mass = np.bincount(kw["cluster"], weights=kw["centring"])
    totals = np.zeros((len(mass), 2))
    np.add.at(totals, kw["cluster"], curve)
    share = mass[mass > 0, None] / mass.sum()
    m = len(share)
    return (totals[mass > 0] - share * curve.sum(0)) / (1 - share) * np.sqrt((m - 1) / m) / n


@pytest.mark.parametrize(
    "kind", ["row", "cluster", "crossed", "JK1", "JKn pairs", "BRR", "bootstrap"]
)
def test_guard_reads_whole_units(kind):
    piece, jac, kw = _attack(kind)
    n = len(piece.fold)
    raw = (piece.design[:, 0] * piece.score * piece.residual) @ np.linalg.inv(jac).T
    linear = L._linear_correct([piece], jac, n, **kw)
    rw = kw["replicates"]
    b, f = (_report(m, kw) for m in (linear.curve, raw))
    units = linear.design.units
    weight = np.ones(units.count)
    if rw is not None:
        means = rw.multipliers.reshape(40, 6, -1).mean(1)
        centre = 1 if rw.mse else means[:, rw.rscales > 0].mean(1, keepdims=True)
        weight = rw.scale * ((means - centre) ** 2 @ rw.rscales)
    t = np.einsum("i,ijk->jk", weight, units.matrices(np.arange(units.count))) / n**2
    inv = np.linalg.inv(np.linalg.cholesky(t))
    a = 1 / max(1, np.linalg.eigvalsh(inv @ (b.T @ b - K * f.T @ f) @ inv.T)[-1])
    assert a < 1
    expected = a * linear.curve + (1 - a) * np.sqrt(K) * raw
    result = L.correct([piece], jac, n, **kw)
    np.testing.assert_allclose(result.curve, expected, atol=1e-8)
    c = np.array([1.0, 0.5])
    se = np.linalg.norm(_report(result.curve, kw) @ c)
    if kind in ("row", "cluster", "crossed", "JK1"):
        assert se == pytest.approx(
            {"row": 0.195, "cluster": 0.0647, "crossed": 0.0639, "JK1": 0.0555}[kind], abs=0.0005
        )
    np.testing.assert_allclose(result.design.deciding_dfs([c]), linear.design.deciding_dfs([c]))
    for j in range(2):
        assert result.coefficient(j, raw[:, j])["score_offset"] == pytest.approx(
            (expected - raw).mean(0)[j], abs=1e-10
        )
    kept = result.keeping(raw, rw)
    assert kept.curve is raw
    if rw is not None:
        scores = _report(expected, kw)
        np.testing.assert_allclose(kept.design.linearized, scores.T @ scores, rtol=1e-8)
    else:
        perm = np.random.default_rng(5).permutation(n)
        shuffled = replace(piece, rows=perm)
        other = L.correct(
            [shuffled],
            jac,
            n,
            **{key: None if v is None else v[np.argsort(perm)] for key, v in kw.items()},
        )
        np.testing.assert_allclose(other.curve[perm], expected, atol=1e-7)
        assert not result.curve[piece.score[:, 0] == 0].any()


@pytest.mark.parametrize(
    ("draw", "term", "value", "error"),
    [
        (33547, "q", -0.04057859, 0.08632769),
        (5193, "t", 0.05512134, 0.03457351),
        (33467, "r", -0.03881058, 0.17939352),
    ],
)
def test_panel_limits_use_the_new_reference(draw, term, value, error):
    from tests.studies import clustered_panel_laws as law
    from tests.studies import few_cluster_longitudinal_designs as designs
    from tests.studies import few_cluster_longitudinal_msm as msm

    name, j = ("k2_l2_none_survival", 11) if draw == 5193 else ("k3_l2_censored_survival", 12)
    d = law.DESIGNS_BY_NAME[name]
    seed = designs.draw_seed(name, "unequal40", j, draw, "property", msm.SEED)
    sample = law.draw(d, j, "unequal40", seed, latent="scaled")
    result = msm.fit_draw("ltmle_cross_fitted_estimated_identity", d, j, sample)
    estimate = result.estimates[f"msm_regimen[{term}]"]
    assert estimate.psi == pytest.approx(value, abs=1e-6)
    assert (estimate.plugin_std_error if draw == 33467 else estimate.std_error) == pytest.approx(
        error, abs=2e-5
    )
    if draw == 33467:
        # Followers who share a treatment level at a visit have one outcome here.
        assert estimate.inference == "constant_node_plugin"
        assert ClusterReference(result.data.cluster).with_deciding(result.estimates).reference_df(
            estimate.name, estimate.influence_curve
        ) == pytest.approx(7.028496657)
    elif draw == 33547:
        assert estimate.ci == pytest.approx((-0.28369, 0.20253), abs=2e-5)


def test_independent_blip_rows():
    from cleverly.longitudinal import BlipProjection
    from tests.studies import blip_projection as study
    from tests.studies import blip_projection_laws as laws

    # The fifth cell in X310's gated stream, draw 227, two folds, split 1.
    def seed(role, folds, split):
        state = np.random.SeedSequence(
            [2026122201, 5, 227, role, folds + 1, split + 1]
        ).generate_state(1)[0]
        return int(state % (2**31 - 1))

    support, probs = laws._support_frame("P")
    points = np.random.default_rng(seed(1, 0, 0)).choice(len(probs), size=500, p=probs)
    features = study._features("P")
    result = BlipProjection(
        sorted(features),
        features=features,
        weights=study._weights("P"),
        weights_kind="known",
        n_folds=2,
        simultaneous=False,
        random_state=seed(2, 2, 1),
        **study.LEARNERS["saturated"](),
    ).fit(support.iloc[points].reset_index(drop=True), **study._columns("P"))
    e = result.estimates["blip_projection[A2:1.0:L2]"]
    assert e.psi == pytest.approx(0.14103117, abs=1e-6)
    assert e.std_error == pytest.approx(0.33965, abs=0.0002)
    assert e.support.label == "experimental"


def test_all_additions_and_silent_denominator(monkeypatch):
    from cleverly.inference.cluster import band_scores

    piece, jac, kw = _attack("crossed")
    n = len(piece.fold)
    rng = np.random.default_rng(1)
    fixed = 0.01 * rng.normal(size=(n, 2)) * piece.score
    free = replace(piece, solves=False, loading=np.diag([0.01, -0.02]), offset=fixed)
    raw = (
        L.first_order_curve([piece], jac, n)
        + fixed
        + ((piece.design[:, 0] * piece.score * piece.residual + fixed) @ free.loading.T)
        @ np.linalg.inv(jac).T
    )
    linear = L._linear_correct([piece, free], jac, n, fixed=fixed, **kw)
    b, f = (_report(m, kw) for m in (linear.curve, raw))
    t = linear.design.units.total() / n**2
    a = L._guard_fraction(b.T @ b, f.T @ f, t)
    assert 0 < a < 1
    expected = a * linear.curve + (1 - a) * np.sqrt(K) * raw
    result = L.correct([piece, free], jac, n, fixed=fixed, **kw)
    np.testing.assert_allclose(result.curve, expected, atol=1e-9)
    scores = _report(expected, kw)
    multiplier = rng.normal(size=len(scores))
    actual = band_scores(result.curve, kw["cluster"], kw["centring"])
    np.testing.assert_allclose(multiplier @ actual[:-1], multiplier @ scores * n * np.sqrt(38 / 39))
    marked = replace(linear, design=replace(linear.design, variance=b.T @ b))
    guarded = L._guard_curve(marked, raw, kw["cluster"], kw["centring"], None)
    np.testing.assert_allclose(guarded.design.variance, scores.T @ scores)
    design = replace(guarded.design, outcomes=(object(),))
    monkeypatch.setattr(L, "silent_variances", lambda *args: np.array([n**2]))
    assert design.silent_shares([1.0, 0.0])[0] == pytest.approx(
        1 / (1 + scores[:, 0] @ scores[:, 0])
    )
    for share in (0.0099, 0.01, 0.0101, 0.0999, 0.10, 0.1001):
        part = L.DecidingCombination(design, np.array([1.0, 0.0]))
        part.__dict__["silent_share"] = share
        assert part.silent_label == (0.01 < share <= 0.10)
        assert part.silent == (share > 0.10)
        assert design.withheld([1.0, 0.0], np.array([share]))[0] == (share > 0.10)


def test_undefined_covariance_keeps_the_linear_record():
    piece, jac, kw = _attack("cluster")
    kw["centring"] = (kw["cluster"] == 0).astype(float)
    linear = L._linear_correct([piece], jac, len(piece.fold), **kw)
    assert L._guard_curve(linear, linear.curve, kw["cluster"], kw["centring"], None) is linear


@pytest.mark.parametrize("splits", [1, 2])
def test_one_active_split_and_later_readouts(monkeypatch, tmp_path, splits):
    import cleverly
    from tests.unit import test_projection_deciding_units as point

    curves = []
    original = L._linear_correct

    def amplify(pieces, jac, n, **kw):
        linear = original(pieces, jac, n, **kw)
        raw = L.first_order_curve(pieces, jac, n, kw.get("fixed"))
        y = linear.curve if curves else 20 * linear.curve
        b = np.cov(y.T) / n
        f = np.cov(raw.T) / n
        t = linear.design.units.total() / n**2
        inv = np.linalg.inv(np.linalg.cholesky(t))
        a = 1 / max(1, np.linalg.eigvalsh(inv @ (b - K * f) @ inv.T)[-1])
        assert (a < 1) == (not curves)
        curves.append(a * y + (1 - a) * np.sqrt(K) * raw)
        design = linear.design
        if design.variance is not None:
            design = replace(design, variance=b)
        return L.Corrected(y, design)

    monkeypatch.setattr(L, "_linear_correct", amplify)
    result = point.fit(point.draw(tuple(range(0, point.ROWS, 3))), repeats=splits)
    assert len(curves) == splits
    names = [point.ONE, point.V, point.X]
    curve = np.mean(curves, axis=0)
    for j, name in enumerate(names):
        np.testing.assert_allclose(result.estimates[name].influence_curve, curve[:, j], atol=1e-9)

    def unexpected(*args, **kwargs):
        pytest.fail("recomputed a split's weight")

    monkeypatch.setattr(L, "_guard_fraction", unexpected)
    grid = {"V": [1.0, 0.0], "X": [0.0, 0.3]}

    def read(fit):
        contrast = fit.contrast(lambda t: t[0] + t[1], names[:2])
        np.testing.assert_allclose(contrast.influence_curve, curve[:, 0] + curve[:, 1], atol=1e-8)
        if splits == 2:
            product_estimate = fit.contrast(lambda t: t[0] * t[1], names[:2])
            values = [
                draw.estimates[point.ONE].psi * draw.estimates[point.V].psi for draw in fit.repeats
            ]
            assert product_estimate.psi == pytest.approx(np.median(values), abs=1e-12, rel=1e-12)
            assert (
                abs(
                    product_estimate.psi - fit.estimates[point.ONE].psi * fit.estimates[point.V].psi
                )
                > 1e-12
            )
        model = fit.effect_curve()
        at = model.predict(grid, interval=True).iloc[0]
        assert at["std_err"] == pytest.approx(contrast.std_error)
        band = model.model.band(grid, random_state=0)
        if splits == 1:
            cov = np.cov(curve.T) / len(curve)
            beta = np.array([fit.estimates[k].psi for k in names[1:]])
            assert fit.heterogeneity_test().statistic == pytest.approx(
                beta @ np.linalg.solve(cov[1:, 1:], beta)
            )
        return contrast.psi, contrast.ci, contrast.support, band.critical_value

    before = read(result)
    path = tmp_path / "saved.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert read(loaded) == before
    for name in names:
        np.testing.assert_array_equal(
            result.estimates[name].influence_curve, loaded.estimates[name].influence_curve
        )


def test_guard_peak_survives_small_blocks(monkeypatch):
    from cleverly.estimators import _memory as memory
    from cleverly.longitudinal import _blip_memory as blip
    from tests.unit.test_point_memory_guard import _projection_prediction

    monkeypatch.setattr(memory, "_block_rows", lambda *args: 1)
    n, p = 10000, 64
    expected = 2 * n * p + 6 * n * p + 4 * n + 4 * p * p
    assert memory.guard_workspace(n, p, n, 0) == expected
    for clusters, columns in ((1, 0), (40, 4)):
        assert memory.guard_workspace(n, p, clusters, columns) >= 3 * n * p
    assert memory.guard_workspace(10, p, 0, 0) >= 16 * p * p
    assert memory.guard_workspace(n, p, 0, 50000) >= 3 * p * 50000
    spec = _projection_prediction(
        {"n": n, "terms": p, "bootstrap": 0}, {"clusters": n}
    ).counts.projection
    assert spec.workspace(n, p) >= 8 * expected
    node = blip.NodeCounts(1, n, 2, 1, 1, p, p, 0, False)
    counts = blip.BlipCounts(n, 1, 2, 1, 1, 1, 0, False, 0, (node,))
    prediction = blip.blip_prediction(counts)
    assert prediction.phases["G1"] >= 8 * expected


def test_inactive_returns_the_same_record():
    piece, jac, _kw = _attack("row")
    n = len(piece.fold)
    raw = L.first_order_curve([piece], jac, n)
    linear = replace(L._linear_correct([piece], jac, n), curve=raw)
    assert L._guard_curve(linear, raw, None, None, None) is linear


def test_hazard_shares_one_active_weight_across_causes(monkeypatch):
    from tests.unit.test_longitudinal_projection_pieces import _hazard

    original = L._linear_correct
    calls = []

    def amplify(pieces, jac, n, **kw):
        linear = original(pieces, jac, n, **kw)
        y = linear.curve.copy()
        width = y.shape[1] // 2
        y[:, :width] *= 30
        raw = L.first_order_curve(pieces, jac, n, kw.get("fixed"))
        b = np.cov(y.T) / n
        assert np.linalg.norm(b[:width, width:]) > 1e-7
        a = L._guard_fraction(b, np.cov(raw.T) / n, linear.design.units.total() / n**2)
        assert 0 < a < 1
        calls.append(a * y + (1 - a) * np.sqrt(K) * raw)
        return L.Corrected(y, replace(linear.design, variance=b))

    monkeypatch.setattr(L, "_linear_correct", amplify)
    result = _hazard(2)
    (expected,) = calls
    for fit in result.msm_fits:
        np.testing.assert_allclose(fit.corrected.curve, expected, atol=1e-8)
    names = ["msm_regimen[1, x]", "msm_regimen[1, y]"]
    delta = result.contrast(lambda t: t[0] - t[1], names)
    c, d = [result.estimates[name].deciding[0].coefficients for name in names]
    np.testing.assert_allclose(delta.influence_curve, expected @ (c - d), atol=1e-8)


@pytest.mark.parametrize(
    "route", ["working model", "difference", "log ratio", "dose", "score", "sdr", "ipsi", "blip"]
)
def test_whole_score_stack_on_an_active_call(route, monkeypatch):
    """Inject a large first column after the linear step. Sum each score independently."""
    from tests.unit import test_blip_projection_record as blip
    from tests.unit import test_continuous_msm as dose
    from tests.unit import test_ipsi_e2e as ipsi
    from tests.unit import test_longitudinal_projection_pieces as panel
    from tests.unit import test_projection_pull_factors as point
    from tests.unit import test_score_silent_cells as score

    linear = L._linear_correct
    guard = L._guard_curve
    expected = []
    checked = []

    def amplify(pieces, jac, n, **kw):
        result = linear(pieces, jac, n, **kw)
        total = np.zeros_like(result.curve)
        for piece in pieces:
            rows = np.arange(n) if piece.rows is None else piece.rows
            at = np.arange(len(rows))
            design = L._take(piece.design, at)
            terms = np.sum(
                design * (L._take(piece.score, at) * L._take(piece.residual, at))[:, :, None],
                axis=1,
            )
            if piece.offset is not None:
                terms += piece.offset
            total[rows] += terms @ piece.loading.T
        raw = np.linalg.solve(jac, total.T).T
        if kw.get("fixed") is not None:
            raw += kw["fixed"]
        y = result.curve.copy()
        y[:, 0] += 1000 * np.cos(np.arange(n))
        b = np.atleast_2d(np.cov(y.T)) / n
        f = np.atleast_2d(np.cov(raw.T)) / n
        a = L._guard_fraction(b, f, result.design.units.total() / n**2)
        assert a < 1
        expected.append(a * y + (1 - a) * np.sqrt(K) * raw)
        design = result.design
        if design.variance is not None:
            design = replace(design, variance=b)
        return L.Corrected(y, design)

    def verify(*args):
        result = guard(*args)
        np.testing.assert_allclose(result.curve, expected[len(checked)], atol=1e-8)
        checked.append(True)
        return result

    monkeypatch.setattr(L, "_linear_correct", amplify)
    monkeypatch.setattr(L, "_guard_curve", verify)
    if route in point.CASES:
        point._fit(point.frame.__wrapped__(), route, monkeypatch)
    elif route == "dose":
        dose._fit()
    elif route == "score":
        score.assess(score.frame(score.pattern(300, 0.0, 0.5, 1.0), z=np.linspace(0.0, 1.0, 300)))
    elif route == "sdr":
        panel.CASES["sdr"]()
    elif route == "ipsi":
        ipsi._constant_fit(
            ipsi.panel.__wrapped__(),
            5.0,
            regimens=ipsi.THREE_TILTS,
            msm=ipsi._log_delta_msm("identity"),
        )
    else:
        blip._fit(censoring=True)
    assert checked and len(checked) == len(expected)
