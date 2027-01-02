"""Equal fold weights in the hidden variance of a policy contrast."""

from dataclasses import replace
from importlib import import_module

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.inference._hidden import _groups, hidden_variance
from cleverly.inference.delta import reference_quantile
from cleverly.inference.node_variance import hazard_bound
from cleverly.interventions import FittedPolicy, ModifiedPolicy, Randomizer, Shift
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal.estimator import _SequentialEstimator

OWNER = np.repeat(np.arange(3), [300, 400, 500])
N = len(OWNER)
KEEP = ModifiedPolicy("keep", apply=lambda a, h: np.asarray(a), policy_kind="known")
ZERO = ModifiedPolicy("zero", apply=lambda a, h: np.zeros(len(a)), policy_kind="known")


def _alternate(*maps):
    choices = iter(maps)
    return FittedPolicy("alternate", fit=lambda f: next(choices), target="fold_average")


def _frame(weighted):
    i = np.arange(N)
    a = i % 2
    y = (i % 20 == 0).astype(int)
    y[np.flatnonzero((a == 1) & (OWNER == 1))[:20]] = 1
    return pd.DataFrame(
        {
            "A": a,
            "B": i // 2 % 2,
            "W": i // 2 % 2,
            "Y": y,
            "w": 1.0 + weighted * (OWNER + i % 3) / 4,
        }
    )


def _share(w):
    return w.sum() / (3 * np.array([sum_w.sum() for sum_w in np.split(w, [300, 700])])[OWNER])


@pytest.fixture
def folds(monkeypatch):
    def partition(self, data, seed=None):
        return Folds(assignment=OWNER, n_folds=3)

    monkeypatch.setattr(TMLE, "_folds", partition)
    monkeypatch.setattr(_SequentialEstimator, "_folds", partition)
    # These tests check each row's algebra at three unequal folds. They read no
    # coverage, so the floor on the folds of one split does not apply.
    monkeypatch.setattr(TMLE, "_exempt_fold_floor", True)
    monkeypatch.setattr(_SequentialEstimator, "_exempt_fold_floor", True)


def _check_curve(ctx, records):
    # Setting the outcome to its targeted prediction removes only the
    # residual, retaining each component's own plug-in and centring terms.
    plugin = replace(ctx, scaled=ctx.targeted.observed).means
    residual = [ctx.means[j].influence_curve - plugin[j].influence_curve for j in (0.0, 1.0)]
    np.testing.assert_allclose(
        _signed(records[0.0], records[1.0]), residual[0] - residual[1], rtol=0, atol=1e-14
    )


def _signed(a, b):
    return sum(sign * e for _, sign, e, _ in _groups(a, b, 0.05))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("route", ["levels", "dose", "ordinary", "copy", "stratum", "randomized"])
def test_point_parts(folds, monkeypatch, weighted, route):
    frame = _frame(weighted)
    options = {"outcome_learner": DummyClassifier(), "treatment_learner": DummyClassifier()}
    fit = {}
    if route == "dose":
        rng = np.random.default_rng(5)
        d = rng.normal(size=N)
        frame["A"] = d
        frame["Y"] = (rng.random(N) < np.where(d > 1, 0.02, 0.1)).astype(int)
        frame["W"] = rng.normal(size=N)
        options.update(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            density_bins=10,
        )
        fit["treatment_kind"] = "continuous"
        policies = [
            _alternate(*(Shift(s, cap=None) for s in (0.5, 0.2, 0.8))),
            Shift(0.0, cap=None),
        ]
    elif route == "randomized":
        mixed = ModifiedPolicy(
            "mix",
            apply=lambda a, h, e: np.asarray(a) * e,
            randomizer=Randomizer((0, 1), (0.75, 0.25)),
            policy_kind="known",
        )
        policies = [_alternate(KEEP, mixed, ZERO), ZERO]
    elif route == "ordinary":
        policies = [KEEP, ZERO]
    elif route == "copy":
        policies = [_alternate(KEEP, KEEP, KEEP), KEEP]
    else:
        policies = [_alternate(KEEP, ZERO, KEEP), ZERO]
    if route == "stratum":
        frame["S"] = (np.arange(N) % 10 < 4 + OWNER).astype(int)
        fit["strata"] = ["S"]
    capture = []
    tmle = import_module("cleverly.estimators.tmle")
    original = tmle._point_records

    def read(ctx, *args):
        records = original(ctx, *args)
        capture.append((ctx, records, args))
        return records

    monkeypatch.setattr(tmle, "_point_records", read)
    result = (
        TMLE(
            policies=policies,
            reference=policies[-1].name,
            n_folds=3,
            random_state=1,
            simultaneous=False,
            **options,
        )
        .fit(
            frame,
            treatment="A",
            outcome="Y",
            covariates=["W", *fit.get("strata", [])],
            weights="w",
            **fit,
        )
        .single()
    )
    if route == "stratum":
        seen = set()
        for ctx, records, _ in capture:
            a = records[0.0]
            rows = a.population.rows
            if len(rows) == N:
                continue
            _check_curve(ctx, records)
            seen.add(len(rows))
            owner = OWNER[rows]
            w = ctx.weights
            mass = np.array([w[owner == j].sum() for j in range(3)])
            np.testing.assert_allclose(a.chances[0].sum(1), w.sum() / (3 * mass[owner]))
        assert len(seen) == 2
        return
    ctx, records, args = capture[-1]
    _check_curve(ctx, records)
    if route == "randomized":
        a = records[0.0]
        np.testing.assert_allclose(
            a.chances[0][:, 1],
            _share(ctx.weights)
            * np.array([1.0, 0.25, 0.0])[OWNER]
            * a.population.nodes[0].bounded[:, 1],
        )
        return
    a, b = records[0.0], records[1.0]
    w = ctx.weights
    design = ctx.submodel.observed
    first = design[:, 0] if route == "ordinary" else _share(w) * design[np.arange(N), OWNER]
    expected = w * (first - design[:, -1]) * (ctx.scaled - ctx.targeted.observed)
    np.testing.assert_allclose(_signed(a, b), expected, atol=1e-14, rtol=0)
    if route == "copy":
        assert a.identical(b) and a.shared(b)
        return
    if route == "ordinary":
        return
    contrast = next(e for e in result.estimates.values() if e.components)
    assert contrast._added == pytest.approx(hidden_variance(a, b, 0.05))
    if route == "levels":
        np.testing.assert_allclose(
            a.chances[0][:, 1], _share(w) * (OWNER != 1) * a.population.nodes[0].bounded[:, 1]
        )
        # Distinguish the held-out fold and level, even where two maps
        # agree. Conflicting component columns must never supply the order.
        nu, *rest = args
        at = (np.arange(N), np.where(OWNER == 1, 0, frame.A))
        other = np.arange(2) != at[1][:, None]
        predictions = 0.1 + OWNER[:, None] / 10 + 0.05 * other
        response = 0.5 + OWNER[:, None] / 10 + 0.05 * other
        nuisance = replace(
            nu,
            outcome=replace(nu.outcome, arms={float(j): np.full(N, 0.9) for j in range(4)}),
            missingness=np.full((N, 5), 0.95),
            record_predictions={None: tuple(predictions.T)},
            record_missingness=response,
        )
        checked = original(ctx, nuisance, *rest)[0.0]
        np.testing.assert_allclose(checked.predictions[0][at], 0.1 + OWNER / 10)
        np.testing.assert_allclose(checked.predictions[0], predictions)
        np.testing.assert_allclose(checked.orders[0][1], nu.propensity.values * response)
    if not weighted:
        assert contrast._added == pytest.approx(
            3.861758e-6 if route == "levels" else 1.948012e-5, rel=1e-6
        )
        if route == "levels":
            bound = (hazard_bound(150, 0.05) * 200 / N / reference_quantile(0.05)) ** 2
            assert bound == pytest.approx(4.267261e-6, rel=1e-6)
            group = next(g for g in _groups(a, b, 0.05) if g[1] == 1)
            assert group[3] == pytest.approx(bound, abs=1e-16)
            assert contrast._added == pytest.approx(bound - group[2] @ group[2] / N**2, abs=1e-16)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("times", [1, 2])
@pytest.mark.parametrize("average", [False, True])
def test_longitudinal_parts(folds, weighted, times, average):
    frame = _frame(weighted)
    frame["B"] = np.arange(N) // 4 % 2
    nodes = ["A", "B"][:times]
    policy = _alternate(KEEP, ZERO, KEEP) if average else KEEP
    plans = [
        DynamicRegimen("alt", (KEEP,) * (times - 1) + (policy,)),
        DynamicRegimen("zero", (KEEP,) * (times - 1) + (ZERO,)),
    ]
    result = LTMLE(
        plans,
        reference="zero",
        outcome_learner=DummyClassifier(),
        pseudo_learner=DummyRegressor(),
        n_folds=3,
        random_state=1,
        simultaneous=False,
    ).fit(
        frame,
        treatment=nodes,
        baseline=["W"],
        outcome="Y",
        weights="w",
        mechanism_law="target",
        treatment_probabilities={n: {j: np.full(N, 0.5) for j in range(2)} for n in nodes},
    )
    e = next(e for e in result.estimates.values() if e.components)
    a, b = (x._record for x in e.components)
    x, z = result.fits.values()
    w = x.obs_weights
    r = _share(w) if average else np.ones(N)
    np.testing.assert_allclose(a.chances[0].sum(1), r)
    if times == 2:
        np.testing.assert_allclose(a.chances[1].sum(1), 1.0)
    # Each regimen targets its own regression. Give both the same residuals
    # to check the signed coefficients of each visit independently.
    for k, step in enumerate(x.steps):
        residual = step.pseudo_outcome - step.targeted
        terms = tuple(residual if j == k else np.zeros(N) for j in range(times))
        expected = w * (r * step.clever - z.steps[k].clever) * residual
        np.testing.assert_allclose(
            _signed(replace(a, residuals=terms), replace(b, residuals=terms)),
            expected,
            rtol=0,
            atol=1e-14,
        )
    if average and times == 1 and not weighted:
        # All 400 followers of "alt" who received level 1 have the outcome 0, so this level takes the
        # whole variance that its rows can hide. Keeping the treatment has the ratio 1, and a fold's
        # share of the plan is N / (3 n_v). The widest cut is the 150 rows of fold 0, whose
        # coefficient is 4 / 3, which sums to 200.
        bound = (hazard_bound(150, 0.05) * 200 / N / reference_quantile(0.05)) ** 2
        assert bound == pytest.approx(4.267261e-6, rel=1e-6)
        assert e._added == pytest.approx(bound, rel=1e-9)


@pytest.mark.parametrize("cv", [False, True])
@pytest.mark.parametrize("calibrate", [False, True])
def test_static_parts(folds, cv, calibrate):
    frame = _frame(True)
    result = (
        TMLE(
            estimands=["ey1", "ey0", "ate"],
            outcome_learner=DummyClassifier(),
            treatment_learner=DummyClassifier(),
            n_folds=3,
            random_state=1,
            simultaneous=False,
            cv_evaluation=cv,
            calibrate_propensity=calibrate,
        )
        .fit(frame, treatment="A", outcome="Y", covariates=["W"], weights="w")
        .single()
    )
    a, b = result["ey1"]._record, result["ey0"]._record
    w = frame.w.to_numpy()
    expected = w / w.mean() * (_share(w) if cv else 1)
    idx = a.population.rows
    np.testing.assert_allclose(a.population.weights, expected[idx])
    node = a.population.nodes[0]
    if calibrate:
        mechanism = result.fluctuations["mean"].variance_mechanism
        np.testing.assert_allclose(node.bounded, mechanism.mean[idx])
        np.testing.assert_allclose(node.raw, mechanism.unbounded_mean[idx])
    g = node.bounded[np.arange(N), node.taken]
    np.testing.assert_allclose(
        _signed(a, b), expected[idx] * (2 * node.taken - 1) * a.residuals[0] / g, atol=1e-14, rtol=0
    )

    if cv and not calibrate:
        # With an intercept in each validation fold the plug-in contrast
        # is constant within that fold, leaving just the residual term.
        np.testing.assert_allclose(
            _signed(a, b), result["ate"].influence_curve[idx], atol=1e-14, rtol=0
        )


def test_incremental_parts():
    from tests.unit.test_correlated_contrast_interval import _tilt

    estimate, taken, _ = _tilt(3.0)
    a, b = (m._record for m in estimate.components)
    # Known g=1/2. Tripling the odds gives .75 versus .5.
    direction = np.sign(a.chances[0][0, 1] - b.chances[0][0, 1])
    np.testing.assert_allclose(
        _signed(a, b), direction * 0.5 * (2 * taken - 1) * a.residuals[0], atol=1e-14, rtol=0
    )


@pytest.mark.parametrize(
    "route", ["single", "stacked", "fold", "strata", "fold_strata", "missing", "numeric", "three"]
)
def test_calibrated_residuals(monkeypatch, route):
    rng = np.random.default_rng(334)
    w = rng.normal(size=1800)
    a = rng.binomial(1, 1 / (1 + np.exp(-2 * w)))
    if route == "three":
        a[::4] = 2
    frame = pd.DataFrame(
        {
            "W": w,
            "A": a,
            "S": np.arange(len(w)) % 2,
            "Y": rng.binomial(1, 0.35, len(w)).astype(float),
        }
    )
    kwargs = {}
    if route == "missing":
        frame.loc[::6, "Y"] = np.nan
        frame["Delta"] = frame.Y.notna().astype(int)
        kwargs["missingness_learner"] = LogisticRegression()
    tmle = import_module("cleverly.estimators.tmle")
    original = tmle._point_records
    sizes = set()

    def capture(ctx, *args):
        records = original(ctx, *args)
        if ctx.raw_submodel is not None:
            sizes.add(ctx.n)
            one, zero = records[1.0], records[0.0]
            unshifted = replace(ctx, raw_submodel=None)
            plugin = replace(unshifted, scaled=ctx.targeted.observed).means

            def difference(means):
                return means[1.0].influence_curve - means[0.0].influence_curve

            score = _signed(one, zero)
            np.testing.assert_allclose(
                score, difference(unshifted.means) - difference(plugin), atol=1e-12, rtol=0
            )
            target = replace(unshifted, submodel=ctx.raw_submodel)
            np.testing.assert_allclose(
                ctx.aligned(score + difference(plugin), difference(target.means)),
                difference(ctx.means),
                atol=1e-12,
                rtol=0,
            )
            if route == "numeric":
                node = one.population.nodes[0]
                assert np.any(node.raw != node.bounded)
                np.testing.assert_allclose(node.bounded, np.clip(node.raw, 0.2, 0.8))
        return records

    monkeypatch.setattr(tmle, "_point_records", capture)
    TMLE(
        estimands=["ey", "ate"],
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=5,
        cross_fit=route != "single",
        cv_evaluation=route.startswith("fold"),
        g_bounds=(0.2, 0.8) if route == "numeric" else "auto",
        calibrate_propensity=True,
        random_state=1,
        simultaneous=False,
        **kwargs,
    ).fit(
        frame,
        treatment="A",
        outcome="Y",
        covariates=["W", "S"],
        delta="Delta" if route == "missing" else None,
        strata="S" if "strata" in route else None,
    )
    assert sizes
    if "strata" in route:
        assert 900 in sizes


def test_calibrated_tilt_parts(monkeypatch):
    from tests.unit.test_missingness_tilt_targeted import _fit, _tilt_targets, tilt_module

    result = _fit(calibrate_propensity=True, estimands=("ey1", "ey0", "ate"))
    original = tilt_module.arm_mean_curves
    residuals = []

    def capture(solve, scaled, observed, received, weights, propensity, gamma):
        psi, curves = original(solve, scaled, observed, received, weights, propensity, gamma)
        # At zero tilt the regression is the targeted outcome. The second
        # call uses the variance propensity before the centring adjustment.
        plugin = weights[:, None] * (solve.outcome - psi)
        residuals.append(curves - plugin)
        return psi, curves

    monkeypatch.setattr(tilt_module, "arm_mean_curves", capture)
    tilted, ok = tilt_module.targeted_tilt_estimates(
        result,
        result.repeats[0],
        list(_tilt_targets(result).values()),
        0.0,
        dict.fromkeys(result.data.arm_codes, 1.0),
    )
    assert ok and len(residuals) == 2
    assert not np.allclose(*residuals)
    one, zero = (arm._record for arm in tilted["ate"].components)
    np.testing.assert_allclose(
        _signed(one, zero), residuals[1][:, 1] - residuals[1][:, 0], atol=1e-12, rtol=0
    )
