"""Follow the complete-data DR equations from the primary fit to the public curve."""

from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.dummy import DummyRegressor

from cleverly import load
from cleverly.data import CausalData
from cleverly.estimators import DRTMLE, _nuisance, _treatment_dispatch, reduced, targeting
from cleverly.utils.bounds import resolve_g_bounds
from tests.conftest import linear_drtmle


def _pair(p):
    return np.column_stack((1 - p, p))


def _scores(record, design, residual):
    assert_allclose(record.score, (design * residual[:, None]).mean(0), atol=1e-13)
    assert_allclose(record.score_scale, np.abs(design).mean(0), atol=1e-13)


def _objective(y, q):
    return np.sum(y * np.log(q) + (1 - y) * np.log1p(-q))


@pytest.mark.parametrize("order", ["drtmle", "benkeser"])
@pytest.mark.parametrize("guard", [("Q",), ("Q", "g")])
@pytest.mark.parametrize("kind", ["univariate", "bivariate"])
@pytest.mark.parametrize("known", [False, True], ids=["estimated", "declared"])
@pytest.mark.parametrize("crossfit", ["foldwise", "pooled"])
def test_refits_and_closing_curve(monkeypatch, order, guard, kind, known, crossfit):
    _check_curve(monkeypatch, order, guard, kind, known, crossfit)


def _check_curve(monkeypatch, order, guard, kind, known, crossfit):
    # Three distinct treatment rates. The first estimated probability remains
    # below the old automatic floor, including on rows with observed treatment.
    group = np.repeat(np.arange(3), 20)
    a = (np.tile(np.arange(20), 3) < np.array([2, 8, 12])[group]).astype(float)
    y = np.tile([0, 1, 0, 1, 1, 0, 1, 1, 0, 0], 6).astype(float)
    raw = np.array([0.18 if known else 0.12, 0.36, 0.58])[group]
    data = CausalData.from_arrays(y, a, raw[:, None])
    if known:
        data = data.with_known_mechanism(raw)
    else:
        monkeypatch.setattr(
            _nuisance,
            "predict_probabilities",
            lambda model, matrix, classes: _pair(np.asarray(matrix)[:, -1]),
        )

    # Fix only the learner outputs. Keep the real reduction inputs, solver,
    # refits, carries, closing and influence-curve construction.
    indicator = _pair(a)
    g = _pair(raw)
    q = np.full_like(g, 0.46)
    bounds = 5 / (np.sqrt(len(y)) * np.log(len(y)))
    counts = Counter()
    latest = {name: np.zeros_like(g) for name in ("qr", "gr1", "gr2")}
    events = []

    def column(learner, *, design, target, fit_mask, task, nuisance, training, slab_masks, **kw):
        name = "qr" if fit_mask is not None else ("gr1" if task == "classification" else "gr2")
        vintage, j = divmod(counts[name], 2)
        counts[name] += 1
        if j == 0:
            events.append(name)
        if name == "qr":
            assert_array_equal(fit_mask, a == j)
            index, response = g[:, j], y - q[:, j]
            # The refit changes the relative slope across the two outer
            # groups. Freezing the initial regression changes the answer.
            multiplier = (group == 1) if j == 0 else np.array([1, 0, 0.7 + 0.4 * vintage])[group]
            value = g[:, j] * multiplier
        elif name == "gr1":
            index = q[:, j] if kind == "univariate" else np.column_stack((q[:, j], g[:, j]))
            response = indicator[:, j]
            value = np.array([0.01, 0.4 + 0.1 * vintage, 0.99])[group]
        else:
            index = q[:, j]
            response = (indicator[:, j] - g[:, j]) / g[:, j]
            value = np.array([-0.1, 0.2 + 0.1 * vintage, 0.5])[group]
        assert_allclose(design, index, atol=1e-14, err_msg=f"{name} design")
        assert_allclose(target, response, atol=1e-14, err_msg=f"{name} response")
        latest[name][:, j] = value
        if crossfit == "pooled":
            assert training is None
            return value, None
        assert len(training) == 3
        for k, (x, z) in enumerate(training):
            rows = nuisance.folds.assignment != k
            assert_array_equal(slab_masks[k], rows)
            assert_allclose(x[rows], index[rows], atol=1e-14)
            assert_allclose(z[rows], response[rows], atol=1e-14)
        return value, np.tile(value, (3, 1))

    def extra():
        u = np.clip(latest["gr1"], bounds, 1 - bounds)
        return latest["gr2"] / u if kind == "univariate" else 1 / g - 1 / u

    solve_q = targeting._solve_reduction_outcome
    solve_g = _treatment_dispatch.solve_treatment

    def outcome(scaled, initial, submodel, *args, transaction, **kw):
        nonlocal q
        equation = transaction.equation
        events.append(equation)
        assert_allclose(initial.observed, (indicator * q).sum(1))
        h = indicator / g
        if equation == "(10)":
            h = indicator * extra()
        elif equation == "(8) and (10)":
            h = np.column_stack((h, indicator * extra()))
        assert_allclose(
            submodel.observed, h, atol=1e-14, err_msg=f"{transaction.step} {equation} design"
        )
        fit = solve_q(scaled, initial, submodel, *args, transaction=transaction, **kw)
        q = np.column_stack([fit.targeted.arms[j] for j in (0, 1)])
        return fit

    def mechanism(response, propensity, covariate, *args, **kw):
        nonlocal g
        events.append("(9)")
        assert_allclose(propensity, g[:, 1])
        assert_allclose(
            covariate,
            latest["qr"] * [-1, 1] / g,
            atol=1e-14,
            err_msg=f"treatment design {events.count('(9)')}",
        )
        fit, diagnostics = solve_g(response, propensity, covariate, *args, **kw)
        g = _pair(fit.propensity)
        return fit, diagnostics

    monkeypatch.setattr(reduced, "_reduced_column", column)
    monkeypatch.setattr(targeting, "_solve_reduction_outcome", outcome)
    monkeypatch.setattr(_treatment_dispatch, "solve_treatment", mechanism)
    settings = linear_drtmle(
        outcome_learner=DummyRegressor(strategy="constant", constant=0.46),
        estimands=("ey0", "ey1", "ate"),
        n_folds=3,
        n_jobs=1,
        reduced_crossfit=crossfit,
        guard=guard,
        reduction=kind,
        update_order=order,
        max_outer=1,
        tol=1e-9,
    )
    result = DRTMLE(**settings).fit(data).single()
    fit = result.fluctuations["mean"]
    record = fit.reduction
    gr = ["gr1", "gr2"] if kind == "univariate" else ["gr1"]
    middle = [*gr, "(10)"] if "g" in guard else []
    outer = ["(9)", *middle, "(8)", "qr"] if order == "drtmle" else ["(8)", *middle, "qr", "(9)"]
    last = "(8) and (10)" if "g" in guard else "(8)"
    assert record.closing >= 2
    assert events == ["qr", *gr, "(8)", *outer, *(["(9)"] * (record.closing - 1)), last]
    assert_allclose(result.nuisance.propensity.arm(1), raw)
    assert_allclose(fit.mechanism.propensity, g[:, 1])
    assert not np.allclose(g[:, 1], raw)
    if not known:
        assert g[0, 1] < bounds
    for name in ["qr", *gr]:
        assert_allclose(getattr(record.reduced, name), latest[name])
    assert not np.allclose(result.nuisance.reduced.qr, latest["qr"])

    observed = (indicator * q).sum(1)
    assert_allclose(fit.targeted.observed, observed)
    residual = y - observed
    assert np.all(residual != 0) and np.ptp(residual) > 0
    _scores(fit, indicator / g, residual)
    _scores(fit.mechanism, latest["qr"] * [-1, 1] / g, a - g[:, 1])
    assert record.trace[-1][-1] == pytest.approx(
        _objective(y, observed) + _objective(a, g[:, 1]), abs=1e-10
    )
    curve = q - q.mean(0) + indicator / g * residual[:, None] - latest["qr"] * (indicator / g - 1)
    if "g" in guard:
        _scores(record, indicator * extra(), residual)
        curve -= indicator * extra() * residual[:, None]
    for j in (0, 1):
        estimate = result[f"ey{j}"]
        assert estimate.psi == pytest.approx(q[:, j].mean())
        assert_allclose(estimate.influence_curve, curve[:, j], atol=1e-8)
    assert_allclose(result["ate"].influence_curve, curve[:, 1] - curve[:, 0], atol=1e-8)


@pytest.mark.parametrize("guard", [(), ("g",), ("Q",), ("Q", "g")])
def test_only_q_guard_tilts_the_declaration(monkeypatch, guard):
    # Four treated in every ten. Both treatment columns are constant,
    # so the free root is the empirical rate irrespective of their units.
    a = np.tile([0] * 6 + [1] * 4, 4).astype(float)
    y = np.tile([0, 1], 20).astype(float)
    w = np.repeat([-1.0, 1.0], 20)
    data = CausalData.from_arrays(y, a, w[:, None]).with_known_mechanism(np.full(40, 0.3))

    def column(learner, *, fit_mask, task, **kwargs):
        if fit_mask is not None:
            return np.full(40, 0.3 if fit_mask[-1] else 0.7), None
        if task == "classification":
            return np.full(40, 0.5), None
        return w / 4, None

    monkeypatch.setattr(reduced, "_reduced_column", column)
    settings = linear_drtmle(
        estimands=("ey0", "ey1", "ate"),
        cross_fit=False,
        guard=guard,
        n_jobs=1,
        tol=1e-10,
        outcome_learner=DummyRegressor(strategy="constant", constant=0.5),
    )
    result = DRTMLE(**settings).fit(data).single()
    fit = result.fluctuations["mean"]
    assert_allclose(result.nuisance.propensity.arm(1), 0.3)
    tilted = "Q" in guard
    if tilted:
        assert_allclose(fit.mechanism.propensity, 0.4, rtol=0, atol=1e-9)
        assert fit.reduction.treatment_policy.automatic
    else:
        assert fit.mechanism is None
        assert fit.reduction is None or fit.reduction.treatment_policy is None
    g = _pair(np.full(40, 0.4 if tilted else 0.3))
    indicator = _pair(a)
    curve = indicator / g * (y - 0.5)[:, None]
    if tilted:
        curve -= [0.7, 0.3] * (indicator / g - 1)
    if "g" in guard:
        curve -= indicator * (w / 2 * (y - 0.5))[:, None]
    for j in (0, 1):
        assert_allclose(result[f"ey{j}"].influence_curve, curve[:, j], atol=1e-9)
    assert_allclose(result["ate"].influence_curve, curve[:, 1] - curve[:, 0], atol=1e-9)


@pytest.mark.parametrize("automatic", [True, False])
def test_equal_pair_full_fit_round_trip(tmp_path, automatic):
    # An estimated .1 is below the automatic reference. Each W x A cell
    # has mean .5. Set qr exactly to zero, as even roundoff in a fitted
    # residual regression can supply a nonzero treatment direction.
    a = np.tile([1] * 4 + [0] * 36, 2).astype(float)
    y = np.tile([0, 1], 40).astype(float)
    data = CausalData.from_arrays(y, a, np.repeat([0, 1], 40)[:, None])
    pair = resolve_g_bounds("auto", data.n)
    setting = "auto" if automatic else pair
    names = ("ey0", "ey1", "ate")
    settings = linear_drtmle(
        estimands=names,
        cross_fit=False,
        guard=("Q",),
        n_jobs=1,
        g_bounds=setting,
        reduced_outcome_learner=DummyRegressor(strategy="constant", constant=0.0),
        outcome_learner=DummyRegressor(strategy="constant", constant=0.5),
    )
    result = DRTMLE(**settings).fit(data).single()
    path = tmp_path / "curve.cleverly"
    result.save(path)
    restored = load(path)
    raw = result.nuisance.propensity.arm(1)
    assert np.all(raw < pair[0])
    p = raw if automatic else np.clip(raw, *pair)
    curve = _pair(a) / _pair(p) * (y - 0.5)[:, None]
    expected = {"ey0": curve[:, 0], "ey1": curve[:, 1], "ate": curve[:, 1] - curve[:, 0]}
    fitted = result.nuisance.reduced.treatment_policy
    assert fitted.setting == setting
    assert fitted.reduced_bounds == fitted.reference_bounds == pair
    assert fitted.rule == ("free" if automatic else "constrained")
    assert fitted.treatment_bounds == (None if automatic else pair)
    assert restored.nuisance.reduced.treatment_policy == fitted
    assert_array_equal(restored.nuisance.propensity.arm(1), raw)
    replay = restored.estimator.retarget(restored.data, restored.nuisance, estimands=names)
    for estimates, draws in (
        (result.estimates, result.fluctuations),
        (restored.estimates, restored.fluctuations),
        replay,
    ):
        fit = draws["mean"]
        assert fit.reduction.reduced.treatment_policy == fitted
        assert fit.reduction.treatment_policy == fitted
        assert_allclose(fit.mechanism.propensity, p, atol=1e-13)
        for name, values in expected.items():
            assert_allclose(estimates[name].influence_curve, values, atol=1e-12)


@pytest.mark.parametrize(
    "mutation,witness",
    [
        ("old_floor", "prime (8) design"),
        ("qr_on_q", "qr design"),
        ("unsigned_gr2", "gr2 response"),
        ("reversed_index", "gr1 design"),
        ("unbounded_gr1", "outer:1 (10) design"),
        ("complement_sign", "treatment design 1"),
        ("stale_closing", "treatment design 2"),
    ],
)
def test_curve_rejects_single_mutation(monkeypatch, mutation, witness):
    # Change one production calculation upstream of the same independent
    # assertions used by the unmodified fit. A solver failure is not a hit.
    kind = "bivariate" if mutation == "reversed_index" else "univariate"
    if mutation == "old_floor":
        build = targeting.build_submodel

        def bounded(data, *args, **kwargs):
            kwargs["bounds"] = resolve_g_bounds("auto", data.n)
            return build(data, *args, **kwargs)

        monkeypatch.setattr(targeting, "build_submodel", bounded)
    elif mutation in ("qr_on_q", "unsigned_gr2", "reversed_index"):
        roles = reduced._roles

        def changed(nuisance, arm, **kwargs):
            columns = roles(nuisance, arm, **kwargs)
            if mutation == "qr_on_q":
                columns["qr"] = nuisance.outcome.arms[arm], columns["qr"][1]
            elif mutation == "unsigned_gr2":
                index, response = columns["gr2"]
                columns["gr2"] = index, np.abs(response)
            else:
                index, response = columns["gr1"]
                columns["gr1"] = index[:, ::-1], response
            return columns

        monkeypatch.setattr(reduced, "_roles", changed)
    elif mutation == "unbounded_gr1":
        monkeypatch.setattr(reduced.ReducedSet, "bounded_gr1", lambda self, bounds: self.gr1)
    elif mutation == "complement_sign":
        design = _treatment_dispatch.reduced_mechanism_covariate

        def flipped(*args, **kwargs):
            return design(*args, **kwargs) * [-1, 1]

        monkeypatch.setattr(_treatment_dispatch, "reduced_mechanism_covariate", flipped)
    else:
        assert mutation == "stale_closing"
        close = targeting._close_at_frozen_reductions

        def stale(data, nuisance, *args, **kwargs):
            kwargs["reduced"] = nuisance.reduced
            return close(data, nuisance, *args, **kwargs)

        monkeypatch.setattr(targeting, "_close_at_frozen_reductions", stale)

    with pytest.raises(AssertionError) as caught:
        _check_curve(monkeypatch, "drtmle", ("Q", "g"), kind, False, "pooled")
    assert witness in str(caught.value)


def test_distinct_training_refits(monkeypatch):
    # Treatment rates .3 and .5. Round one fits an intercept (.4).
    # The new qr slope doubles in the second group, forcing round two.
    group = np.repeat([0, 1], 20)
    a = (np.tile(np.arange(20), 2) < 6 + 4 * group).astype(float)
    y = np.tile([0, 1], 20).astype(float)
    data = CausalData.from_arrays(y, a, group[:, None])
    monkeypatch.setattr(
        _nuisance,
        "predict_probabilities",
        lambda model, matrix, classes: np.tile([0.7, 0.3], (len(matrix), 1)),
    )
    # Each fold carries the production coefficient on its own design.
    # Rebuild those probabilities without reading the returned carries.
    factors = np.array([0.6, 0.8, 1.2])[:, None]
    slab_p = np.full((3, data.n), 0.3)
    slopes = np.ones_like(slab_p)
    seen = Counter()

    def column(learner, *, fit_mask, task, training, nuisance, design, **kw):
        name = "qr" if fit_mask is not None else ("gr1" if task == "classification" else "gr2")
        vintage, j = divmod(seen[name], 2)
        seen[name] += 1
        if name == "gr1":
            return np.full(data.n, 0.5), np.full_like(slab_p, 0.5)
        for k, (x, z) in enumerate(training):
            rows = nuisance.folds.assignment != k
            g = slab_p[k] if j else 1 - slab_p[k]
            if vintage:
                assert not np.allclose(g[rows], nuisance.propensity.arm(j)[rows])
            if name == "qr":
                assert_allclose(x[rows], g[rows], rtol=0, atol=1e-13)
            else:
                expected = ((a == j) - g) / g
                assert_allclose(z[rows], expected[rows], rtol=0, atol=1e-13)
        if name == "gr2":
            value = 0.2 * (2 * group - 1)
            return value, np.tile(value, (3, 1))
        if j == 0:
            return np.zeros(data.n), np.zeros_like(slab_p)
        slope = 1 + group * (vintage > 0)
        slopes[:] = factors * slope
        return design * slope, slab_p * slopes

    dispatch = _treatment_dispatch.TreatmentDispatch
    solve = dispatch.solve

    def track(self, response, targeted_g, reduced, tol, slabs, companion, step):
        fit = solve(self, response, targeted_g, reduced, tol, slabs, companion, step)
        if step.startswith("outer:"):
            assert slabs is not None
            odds = slab_p / (1 - slab_p) * np.exp(slopes * fit.epsilon[1])
            slab_p[:] = odds / (1 + odds)
            if step == "outer:1":
                assert_allclose(fit.propensity, 0.4, atol=1e-10, rtol=0)
                assert np.unique(slab_p[:, 0]).size == 3
        else:
            assert slabs is None
        return fit

    monkeypatch.setattr(reduced, "_reduced_column", column)
    monkeypatch.setattr(dispatch, "solve", track)
    settings = linear_drtmle(
        outcome_learner=DummyRegressor(strategy="constant", constant=0.5),
        estimands=("ate",),
        n_folds=3,
        n_jobs=1,
        reduced_crossfit="foldwise",
        guard=("Q", "g"),
        update_order="drtmle",
        max_outer=2,
        tol=1e-10,
    )
    result = DRTMLE(**settings).fit(data).single()
    assert result.fluctuations["mean"].reduction.rounds == 2
    assert seen == {"qr": 6, "gr1": 6, "gr2": 6}
