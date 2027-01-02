"""Targeting in returned variance refits, including solves hidden by projection."""

import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeContrast, ReplicateDesign
from cleverly._warnings import muted, suppressed
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataWarning
from cleverly.inference.multiplier import simultaneous_bands
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import LTMLE, DynamicRegimen, LongitudinalData
from cleverly.longitudinal import estimator as module
from tests.unit.test_cluster_jackknife import fit_point, glm_learners, point_frame
from tests.unit.test_cluster_jackknife_fitted import scripted, to_arm

BOTH = {"zero": [0], "one": [1]}
ONE = {"one": [1]}
TOL = {"atol": 1e-10, "rtol": 1e-8}


def sample(seed=90000, n=96, p=0.08):
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    a = i % 2
    w = rng.normal(size=n)
    y = rng.binomial(1, np.where(a, p, 0.32))
    return pd.DataFrame({"g": i // 12, "w": w, "a": a, "y": y}), rng


def model(**options):
    return LTMLE(
        **{
            "regimens": BOTH,
            "n_folds": 1,
            "random_state": 0,
            "treatment_learner": LogisticRegression(),
            "outcome_learner": LinearRegression(),
            "node_bounds": {1: (0.03, 1.0)},
            "cluster_variance": "jackknife",
            **options,
        }
    )


def data(frame, **options):
    survival = "z" in frame
    return LongitudinalData.from_frame(
        frame,
        baseline=["w"],
        treatment="a" if survival else ["a"],
        outcome=["y", "z"] if survival else "y",
        **{"id": "g", **options},
    )


def unchanged(result, control):
    assert module._exact_replay_equal(result.estimates, control.estimates)
    assert module._exact_replay_equal(result.simultaneous, control.simultaneous)
    assert tuple(w for w in result.fit_warnings if w not in alerts(result)) == control.fit_warnings
    assert result.converged == control.converged


def trace(est, prepared, *, compare=True):
    returned = []
    refit = LTMLE.refit

    def capture(self, *args, **kwargs):
        result = refit(self, *args, **kwargs)
        returned.append(result)
        return result

    with patch.object(LTMLE, "refit", capture), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = est.fit(prepared)
    if compare and alerts(result):
        with patch.object(module, "_bound_refit_witness", return_value=None), muted():
            unchanged(result, est.fit(prepared))
    return result, returned


def alerts(result):
    return [w for w in result.fit_warnings if "node_bounds" in w.message and "refit" in w.message]


def check(result, count, *details):
    (record,) = alerts(result)
    assert record.count == 1
    assert record.category == "DataWarning"
    for token in (f"{count} returned", *details):
        assert token in record.message


@pytest.mark.parametrize(
    "scale,pair", [("binary", (0.03, 1.0)), ("upper", (0.0, 0.97)), ("units", (10.6, 30.0))]
)
def test_mean(scale, pair):
    frame, _ = sample()
    treated = frame[frame.a == 1]
    assert (treated.y.sum(), len(treated)) == (2, 48)
    rare = [k for k in range(8) if treated.y[treated.g != k].sum() / 42 < 0.03]
    assert len(rare) == 2 and rare[0] == 1
    options = {}
    if scale == "upper":
        frame.y = 1 - frame.y
    if scale == "units":
        frame.y = 10 + 20.0 * frame.y
        options["q_bounds"] = (10.0, 30.0)
    result, refs = trace(model(node_bounds={1: pair}, **options), data(frame))
    assert result.converged
    assert [
        k for k, r in enumerate(refs) if not r.fits["one"].steps[0].fluctuation.converged
    ] == rare
    zero, one, diff = result.estimates.values()
    cov = one.jackknife.covariance
    values = np.array([[r.estimates[name].psi for name in cov.names] for r in refs])
    np.testing.assert_array_equal(cov.leave_one_out, values)
    delta = values - values.mean(axis=0)
    np.testing.assert_allclose(cov.matrix, 7 / 8 * delta.T @ delta, **TOL)
    assert all(e.ci for e in (zero, one, diff))
    check(result, 2, "cluster code 1", "'one'", "grid time 1.0", repr(pair))


def hazard(**options):
    frame, rng = sample(412, 240, 0.1)
    frame.g = np.arange(240) // 30
    frame["z"] = np.maximum(frame.y, rng.binomial(1, 0.2, 240))
    return model(
        **{
            "regimens": ONE,
            "horizons": [1],
            "survival_model": "hazard",
            "outcome_learner": LogisticRegression(),
            "node_bounds": {1: (0.065, 1.0)},
            **options,
        }
    ), data(frame)


@pytest.mark.parametrize("arms", [ONE, BOTH])
def test_hazard(arms):
    result, refs = trace(*hazard(regimens=arms))
    assert result.converged
    failed = {
        k: h for k, r in enumerate(refs) if not (h := next(iter(r.fits.values())).hazard).converged
    }
    assert list(failed) == [5, 7]
    assert all(not h.bound_excludes_data for h in failed.values())
    assert all(e.ci for e in result.estimates.values())
    check(result, 2, "cluster code 5", repr(tuple(arms)), "horizons (1,)", "(0.065, 1.0)")


def pool(isotonic):
    rng = np.random.default_rng(400)
    i = np.arange(96)
    w = rng.normal(size=96)
    y = rng.binomial(1, 0.30, 96)
    frame = pd.DataFrame(
        {"g": i // 12, "w": w, "a": i % 2, "y": y, "z": np.maximum(y, rng.binomial(1, 0.06, 96))}
    )
    return model(
        regimens=ONE, isotonic=isotonic, horizons=[1, 2], node_bounds={1: (0.0, 0.36)}
    ), data(frame)


def test_pooled():
    result, refs = trace(*pool(True))
    moves = refs[6].isotonic_moves
    assert len(moves) == 2 and moves[0][-1] == moves[1][-1]
    assert moves[0][-2] > moves[1][-2]
    assert all(e.ci for e in result.estimates.values())
    check(result, 1, "cluster code 6", "horizon 2", "node 1")

    raw, unpooled = trace(*pool(False))
    assert not unpooled[6].isotonic_moves
    check(raw, 1, "horizon 2")
    for fit, draws in ((result, refs), (raw, unpooled)):
        first, second = fit.values()
        risks = first.jackknife.covariance.leave_one_out
        np.testing.assert_array_equal(risks, [[e.psi for e in r.values()] for r in draws])
        mean = fit.rmst("one", 2)
        diff = fit.contrast(lambda z: z[1] - z[0], list(fit))
        assert mean.ci and diff.ci
        np.testing.assert_allclose(
            [mean.psi, diff.psi], [2 - first.psi, second.psi - first.psi], **TOL
        )
    earlier = replace(refs[6], estimates=dict(list(refs[6].items())[:1]))
    assert "horizon 2" in module._bound_refit_witness(earlier)


@pytest.mark.parametrize(
    "bounds", [None, {}, {1: (0.0, 1.0)}, {1: (1e-12, 1.0)}, {1: (0.001, 0.99)}]
)
def test_quiet(bounds):
    result, refs = trace(model(node_bounds=bounds), data(sample()[0]))
    assert len(refs) == 8 and not alerts(result)


def test_cap():
    prepared = data(sample()[0])
    for bounds in (None, {1: (0.001, 0.999)}):
        result, refs = trace(model(step_bound=1e-5, max_iter=1, node_bounds=bounds), prepared)
        assert all(not r.converged for r in refs)
        if bounds:
            check(result, 8, "cluster code 0")
        else:
            assert not alerts(result)


def test_hazard_records():
    est, prepared = hazard(
        horizons=[1, 2],
        node_bounds={1: (0.01, 1.0), 2: (0.02, 1.0)},
        cluster_variance="influence_curve",
    )
    result = est.fit(prepared)
    draw = result.repeats[0]
    early, late = draw.fits.values()
    first, second = draw.replay_recipe.node_bounds[None].values()
    second = replace(second, time=2.75)

    def witness(a, b, bounds):
        fits = dict(
            zip(draw.fits, (replace(early, hazard=a), replace(late, hazard=b)), strict=True)
        )
        recipe = replace(draw.replay_recipe, node_bounds=bounds)
        copied = replace(draw, fits=fits, replay_recipe=recipe)
        return module._bound_refit_witness(replace(result, _repeats=(copied,)))

    good = replace(early.hazard, converged=True)
    bad = replace(late.hazard, converged=False)
    detail = witness(good, bad, {None: {1: first, 2: second}})
    for token in (
        "horizons (2,)",
        "node 1",
        "node 2",
        "2.75",
        repr(first.reported),
        repr(second.reported),
    ):
        assert token in detail
    later = {"other": {2: second}}
    assert witness(replace(good, converged=False), replace(bad, converged=True), later) is None
    shared = replace(bad, algorithm="one_step", targets=good.targets + bad.targets)
    detail = witness(shared, shared, later)
    assert "'other'" in detail and "horizons (1, 2)" in detail
    backward = replace(shared, nodes=(good, bad))
    assert witness(backward, backward, later)
    assert witness(good, replace(backward, converged=True), later) is None


def test_many_hazard_bounds():
    est, prepared = hazard(cluster_variance="influence_curve")
    result = est.fit(prepared)
    (draw,) = result._repeats
    (fit,) = draw.fits.values()
    (bound,) = draw.replay_recipe.node_bounds[None].values()
    fits = dict.fromkeys(draw.fits, replace(fit, hazard=replace(fit.hazard, converged=False)))
    causes = {f"c{k}": {1: bound} for k in range(module._WARNED_NAMES + 2)}
    recipe = replace(draw.replay_recipe, node_bounds=causes)
    copied = replace(
        result,
        data=replace(result.data, time_grid=(4.5, 7.0)),
        _repeats=(replace(draw, fits=fits, replay_recipe=recipe),),
    )
    detail = module._bound_refit_witness(copied)
    assert detail.count("grid time") == module._WARNED_NAMES
    assert "2 more" in detail
    assert "horizons (4.5,)" in detail


def test_cause_and_grid():
    # Solves stop short at other causes and nodes too: the bound decides which one is named.
    rng = np.random.default_rng(5)
    n, grid = 240, [2.0, 3.0, 6.0]
    code = rng.choice(3, size=n, p=[0.4, 0.25, 0.35])
    frame = pd.DataFrame(
        {
            "g": np.arange(n) // 40,
            "w": rng.normal(size=n),
            "a": np.arange(n) % 2,
            "time": np.where(code > 0, rng.choice(grid, size=n), 8.0),
            "event": code,
        }
    )
    prepared = LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="a",
        baseline=["w"],
        grid=grid,
        causes={1: "first", 2: "second"},
        id="g",
    )
    options = {
        "horizons": grid[2:],
        "pseudo_learner": LinearRegression(),
        "competing_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "step_bound": 1e-5,
        "max_iter": 1,
    }
    result, refs = trace(model(node_bounds={"second": {3.0: (0.001, 0.999)}}, **options), prepared)
    stopped = [
        {
            (fit.cause, step.time)
            for fit in ref.fits.values()
            for step in fit.steps
            if not step.fluctuation.converged
        }
        for ref in refs
    ]
    matches = [k for k, seen in enumerate(stopped) if ("second", 2) in seen]
    assert matches and {("first", 3), ("second", 3)} <= stopped[matches[0]]
    check(
        result,
        len(matches),
        f"cluster code {matches[0]}.",
        "cause 'second'",
        "horizon 6.0",
        "node 2 (grid time 3.0, outcome bounds (0.001, 0.999))",
    )


def policy():
    step, calls = scripted([to_arm(a) for a in (0, 1, 1, 1, 1)])
    arms = [DynamicRegimen("q", (step,)), DynamicRegimen("fixed", (0,))]
    return model(regimens=arms, n_folds=5, simultaneous=False), calls


def test_held_policy():
    prepared = data(sample(39310, 240, 0.1)[0])
    est, calls = policy()
    result, refs = trace(est, prepared, compare=False)
    assert len(calls) == 5 and len(refs) == 20
    failed = {}
    for k, ref in enumerate(refs):
        solve = ref.fits["q, fold average"].steps[0].fluctuation
        if not solve.converged:
            assert solve.failure is None and solve.folds[0].converged
            failed[k] = [i for i, v in enumerate(solve.folds) if not v.converged]
    assert failed == {3: [4], 5: [2], 17: [1]}
    check(result, 3, "cluster code 3", "'q, fold average'")
    with patch.object(module, "_bound_refit_witness", return_value=None):
        control, other = trace(policy()[0], prepared, compare=False)
    unchanged(result, control)
    for left, right in zip(refs, other, strict=True):
        assert module._exact_replay_equal(
            left.fits["q, fold average"].steps[0].fluctuation,
            right.fits["q, fold average"].steps[0].fluctuation,
        )


def test_frozen_split():
    frame, _ = sample()
    frame.g = np.arange(96) // 6
    prepared = data(frame)
    est = model(n_folds=5)
    original, _ = trace(est, prepared)
    draw = original.repeats[0]
    with muted():
        frozen = est.refit(prepared, frozen_folds=(draw.folds,), frozen_seeds=(draw.seed,))
        check(frozen, 2, "cluster code 2")
        with patch.object(module, "_bound_refit_witness", return_value=None):
            unchanged(
                frozen, est.refit(prepared, frozen_folds=(draw.folds,), frozen_seeds=(draw.seed,))
            )
    with pytest.raises(CapabilityError):
        est.refit(prepared, frozen_folds=(draw.folds, draw.folds))
    with pytest.raises(CapabilityError):
        model(n_folds=5, repeats=2).fit(prepared)


@pytest.mark.parametrize("case", ["zero_mass", "constant", "separated", "lost"])
def test_cluster_edges(case):
    frame, _ = sample()
    frame["weight"] = 1.0
    if case == "zero_mass":
        frame.loc[frame.g == 7, "weight"] = 0
    elif case == "constant":
        frame.y = 0
    elif case == "separated":
        frame.loc[frame.a == 1, "y"] = 0
    else:
        frame.loc[frame.g != 1, "a"] = 0
    result, refs = trace(model(), data(frame, weights="weight"))
    zero, one, _ = result.values()
    if case == "lost":
        assert len(refs) == 7 and zero.jackknife.failed_refits == (1,)
        assert not alerts(result)
    elif case == "zero_mass":
        assert len(refs) == 7
        check(result, 2, "cluster code 1")
    else:
        assert one.std_error > 0 and one.ci
        check(result, 8, "'zero'" if case == "constant" else "'one'")


@pytest.mark.parametrize("error", [ValueError, module.KeepingError])
def test_raised_refit(error):
    prepared = data(sample()[0])
    with patch.object(LTMLE, "refit", side_effect=error("injected")), muted():
        if error is module.KeepingError:
            with pytest.raises(error, match="injected"):
                model().fit(prepared)
        else:
            result = model().fit(prepared)
            assert not alerts(result)
            assert next(iter(result.values())).jackknife.failed_refits == tuple(range(8))


def replicate(scale=1.0, mse=True, *, lost=False, **options):
    frame, _ = sample(408, 144, 0.07)
    frame["wt"] = 1.0
    names = [f"r{k}" for k in range(12)]
    for k, name in enumerate(names):
        frame[name] = (frame.g != k) * 12 / 11
    scales = [1.0] * 12
    if scale is not None:
        frame["extra"] = 2.0 * (frame.index < 72)
        names.append("extra")
        scales.append(scale)
    if lost:
        frame["lost"] = 2.0 * (frame.a == 0)
        names.append("lost")
        scales.append(1.0)
    design = ReplicateDesign(
        tuple(names), "other", scale=11 / 12, rscales=tuple(scales), degf=11, mse=mse
    )
    prepared = data(frame, id=None, weights="wt", replicates=design)
    return model(
        **{
            "regimens": ONE,
            "replicate_variance": "refit",
            "cluster_variance": "influence_curve",
            **options,
        }
    ), prepared


@pytest.mark.parametrize("mse", [True, False])
def test_replicates(mse):
    errors = []
    for scale in (None, 0.0, 1.0):
        est, prepared = replicate(scale, mse)
        result, refs = trace(est, prepared)
        (e,) = result.values()
        errors.append(e.std_error)
        rw = prepared.replicates
        assert len(refs) == len(rw.columns)
        values = np.array([next(iter(r.values())).psi for r in refs])
        weights = np.asarray(rw.rscales)
        center = e.psi if mse else values[weights > 0].mean()
        variance = 11 / 12 * sum(weights * (values - center) ** 2)
        np.testing.assert_allclose(e.replicate.covariance.matrix, [[variance]], **TOL)
        if scale:
            check(result, 1, "column 'extra'")
            band = simultaneous_bands(
                result.estimates, n_replicates=40000, random_state=0, band_reference="t"
            )
            assert band.reference == "t" and band.reference_df[e.name] == 11
        else:
            assert not alerts(result)
    assert errors[0] == errors[1] != errors[2]


def test_lost_follower():
    result, refs = trace(*replicate(lost=True))
    assert len(refs) == 13
    (e,) = result.values()
    assert e.replicate.failed_replicates == (13,)
    assert e.inference == "replicate_refit_plugin"
    check(result, 1, "column 'extra'")
    index = result.fit_warnings.index(alerts(result)[0])
    assert index > 0 and "lost" in result.fit_warnings[index - 1].message


def test_replicate_split():
    est, prepared = replicate()
    folds = Folds(np.arange(144) // 12 % 5, 5)
    with pytest.raises(CapabilityError):
        est.refit(prepared, frozen_folds=(folds,))
    with pytest.raises(CapabilityError):
        replicate(n_folds=5)[0].fit(prepared)


def study_fit(frame, jobs):
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(outcome="y", treatment=("a",), baseline=("w",), cluster="g"),
    )
    return study.estimate(
        RegimeContrast(BOTH, reference="zero"),
        cross_fit=False,
        random_state=0,
        treatment_learner=LogisticRegression(),
        outcome_learner=LinearRegression(),
        node_bounds={1: (0.03, 1.0)},
        cluster_variance="jackknife",
        n_jobs=jobs,
    )


@pytest.mark.parametrize("study", [False, True])
def test_order(study):
    frame, _ = sample()

    def fit(jobs):
        return study_fit(frame, jobs) if study else model(n_jobs=jobs).fit(data(frame))

    with parallel_config(backend="threading"), muted():
        serial = fit(1)
        parallel = fit(2)
        with patch.object(module, "_bound_refit_witness", return_value=None):
            unchanged(serial, fit(1))
            unchanged(parallel, fit(2))
    check(serial, 2, "cluster code 1")
    assert serial.fit_warnings == parallel.fit_warnings
    assert module._exact_replay_equal(serial.estimates, parallel.estimates)


def test_filters_and_saved():
    prepared = data(sample()[0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with muted():
            result = model().fit(prepared)
        check(result, 2, "cluster code 1")
        (record,) = alerts(result)
        loaded = loads(dumps(result))
        assert loaded.fit_warnings == result.fit_warnings
        assert "node_bounds" in str(loaded.summary())
        names = list(loaded)[:2]
        diff = loaded.contrast(lambda z: z[1] - z[0], names)
        ratio = loaded.ratio(*names)
        np.testing.assert_allclose(
            [diff.std_error, ratio.std_error], [0.05746373451311155, 0.35101080812201557], **TOL
        )
        assert not caught
        with suppressed():
            assert not alerts(model().fit(prepared))
        again = loaded.estimator.refit(loaded.data)
        assert alerts(again) == [record]
        assert [str(w.message) for w in caught] == [record.message]
        with patch.object(module, "_bound_refit_witness", return_value=None):
            unchanged(again, loaded.estimator.refit(loaded.data))
        warnings.simplefilter("error", DataWarning)
        with pytest.raises(DataWarning, match="node_bounds"):
            model().fit(prepared)


def test_refutation():
    result, _ = trace(model(), data(sample()[0]))
    with muted():
        report = result.diagnostics.refute(
            estimand=list(result)[2], tests=("random_common_cause",), n_replicates=2, random_state=0
        )
    assert sum(w.count for w in report.refit_warnings if "node_bounds" in w.message) == 2
    check(result, 2, "cluster code 1")


def test_other_routes():
    with (
        patch.object(module, "_bound_refit_witness", side_effect=AssertionError) as witness,
        muted(),
    ):
        point = fit_point(point_frame(12), **glm_learners())
        assert not alerts(point)
        est, prepared = replicate(replicate_variance="linearized")
        assert not alerts(est.fit(prepared))
        ic = model(cluster_variance="influence_curve").fit(data(sample()[0]))
        assert not alerts(ic)
        module.longitudinal_truncation_curve(ic, [0.01])
        witness.assert_not_called()
