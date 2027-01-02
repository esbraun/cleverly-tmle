"""Regression endpoints in marginal structural survival models."""

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators.serialize import dumps, loads
from cleverly.inference.influence import _EventHit
from cleverly.inference.results import smooth_contrast
from cleverly.interventions import Incremental
from cleverly.longitudinal import IPSI, SDR, DynamicRegimen
from cleverly.msm import MSM


def sample(i, first=False, weighted=False, n=600, rare=0.01, common=0.2, share=0.5):
    r = np.random.default_rng([0xF401DA81, 0xBC481E23, i, 718243])
    w = r.integers(2, size=n)
    a = (r.random(n) < share).astype(int)
    wt = (r.random(n) >= 0.2) if weighted else np.ones(n)
    p = np.where(a, rare, 0.2)
    q = np.where(a, common, 0.2)
    y = r.random(n) < (p if first else q)
    z = y | (r.random(n) < (q if first else p))
    return pd.DataFrame(
        {
            "W": w,
            "A": a,
            "B": np.where(y, np.nan, r.integers(2, size=n)),
            "wt": wt * 1.0,
            "Y1": y * 1.0,
            "Y2": z * 1.0,
        }
    )


def design(label, horizon, frame):
    return np.column_stack((np.ones(len(frame)), np.full(len(frame), float(label == "a"))))


def fit(d, cls, msm=True, tilt=False, folds=1, **kw):
    options = kw.pop("options", {})
    outcome = kw.pop("outcome", ["Y1", "Y2"])
    delta = kw.pop("delta", 2.0 if tilt else 1.0)
    mass = kw.pop("mass", None)
    model = MSM(
        design=kw.pop("basis", design),
        terms=kw.pop("terms", ("intercept", "a")),
        link=kw.pop("link", "identity"),
        design_kind="known",
        weights=mass,
        weights_kind="known" if mass else None,
    )
    plans = {"a": 1, "b": 0}
    treatment = "A"
    if "late" in d:
        if "both" in d:
            plans = [DynamicRegimen(k, (v, 1)) for k, v in plans.items()]
        treatment = ["A", "B"]
    if cls is IPSI:
        treatment = ["A", "B"]
        plans = [DynamicRegimen(k, (v, Incremental(delta))) for k, v in plans.items()]
    estimator = cls(
        plans,
        msm=model if msm else None,
        reference=None if msm else "b",
        simultaneous=kw.pop("simultaneous", False),
        n_folds=folds,
        random_state=17401631,
        outcome_learner=LogisticRegression(),
        pseudo_learner=None if kw.get("survival_model") == "hazard" else LinearRegression(),
        treatment_learner=LogisticRegression(),
        horizons=kw.pop("horizons", [2]),
        **kw,
    )
    if "replicates" in options:
        from cleverly.longitudinal import LongitudinalData

        return estimator.fit(
            LongitudinalData.from_frame(
                d, baseline=["W"], outcome=outcome, treatment=treatment, weights="wt", **options
            )
        )
    return estimator.fit(
        d,
        **options,
        outcome=outcome,
        treatment=treatment,
        baseline=["W"],
        **({} if d.wt.eq(1).all() else {"weights": "wt"}),
    )


def panel(i):
    r = np.random.default_rng([0xF4A810E1, 0xC1403371, i, 131404])
    w, a = r.integers(2, size=(2, 2400))
    y = r.random(2400) < 0.2
    b = np.where(y, np.nan, (r.random(2400) < 0.06) * 1.0)
    z = y | (r.random(2400) < np.where(a, 0.055, 0.001))
    return pd.DataFrame(
        {
            "W": w,
            "A": a,
            "B": b,
            "Y1": y * 1.0,
            "Y2": z * 1.0,
            "wt": 1.0,
            "late": True,
            "both": True,
        }
    )


A = "msm_regimen[a]"
I = "msm_regimen[intercept]"


def test_two_empty_plans():
    d = panel(205)
    assert sorted(d.A[d.B == 1].value_counts()) == [47, 64]
    assert not d.Y2[d.B == 1].any()
    r = fit(d, SDR)
    a, b = r.estimates[A], r.estimates[I]
    assert 0 < b.psi < 1 and 0 < b.psi + a.psi < 1
    assert a.psi == pytest.approx(-0.00470745, abs=0.0001)
    assert a.plugin_interval[1] < 0.8 * (0.055 - 0.001)
    assert not a.supplies_inference and not b.supplies_inference
    assert [x[:4] for x in a._event_hits] == [("a", None, 2, 2), ("b", None, 2, 2)]
    assert b._event_hits == a._event_hits[1:]


@pytest.mark.parametrize("engine", [SDR, IPSI])
@pytest.mark.parametrize("link", ["identity", "log", "logit"])
def test_selective(engine, link):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fit(sample(6), engine, tilt=True, link=link)
    a, b = r.estimates[A], r.estimates[I]
    assert b.supplies_inference
    assert not a.supplies_inference
    assert a._event_hits[0][:4] == ("a", None, 2, 2)
    note = a.to_dict()["event_free_visits"]
    assert sum(note in str(w.message) for w in caught) == 1
    assert "event_free_visits" not in b.to_dict()
    saved = loads(dumps(r))
    assert saved.estimates[A]._event_hits == a._event_hits
    assert saved.contrast(lambda x: x[0] + x[1], [I, A])._event_hits == a._event_hits
    assert saved.contrast(lambda x: x[0], [I]).supplies_inference
    for frame in [r.to_frame(), r.coefficients("link" if link == "identity" else "ratio")]:
        assert frame.event_free_visits.dropna().tolist() == [note]
    if link == "identity" and engine is SDR:
        direct = list(fit(sample(6), SDR, msm=False).estimates.values())[-1]
        assert not direct.supplies_inference and direct.psi == pytest.approx(a.psi)


def test_positive_weight():
    d = sample(1, weighted=True)
    for x in (
        d,
        d[d.wt > 0].reset_index(drop=True),
        d.assign(wt=3 * d.wt),
        d.iloc[::-1].reset_index(drop=True),
    ):
        assert not fit(x, SDR).estimates[A].supplies_inference
    d.loc[d.index[(d.A == 1) & (d.Y1 == 0) & (d.Y2 == 1)][0], "wt"] = 1.0
    assert not fit(d, SDR).estimates[A]._event_hits


def test_repeated():
    r = fit(sample(6), SDR, folds=5, repeats=3)
    assert not r.estimates[A].supplies_inference
    assert len(r.estimates[A]._event_hits) == 1
    assert r.contrast(lambda x: x[0], [I, A])._event_hits == r.estimates[A]._event_hits


@pytest.mark.parametrize("engine", [SDR, IPSI])
def test_calendar(engine):
    r = fit(sample(10, first=True), engine, tilt=True)
    a = r.estimates[A]
    f = r.msm_fits[0].fits[0]
    assert not a._event_hits
    s = f.steps[0]
    y = s.pseudo_outcome if s.regression_target is None else s.regression_target
    assert s.trained_on.sum() == 294 and np.ptp(y[s.trained_on]) > 0
    if engine is SDR:
        assert (a.psi, *a.ci) == pytest.approx((-0.209170, -0.278778, -0.139563), abs=0.000002)
    else:
        assert a.inference == "sparse_arm_plugin"


def test_cause_and_time():
    from cleverly.longitudinal.sequential import constant_target

    for values in ([], [0.4, 0.4], [0.0, 1.0]):
        assert constant_target(np.array(values), np.ones(len(values), bool)) is None
    d = sample(6)
    d["C1"] = 0.0
    d["D2"] = d.Y1
    d["C2"] = 1 - d.Y1
    for left, right in [("C", "D"), ("D", "C")]:
        r = fit(d, SDR, outcome={left: ["C1", "C2"], right: ["Y1", "D2"]})
        hits = [h for item in r.estimates.values() for h in item._event_hits]
        assert {h.cause for h in hits} == {left, right}
        assert all(h.all_events == (h.cause == left) for h in hits if h.visit == 2)
        assert any(h.visit == 2 and h.all_events for h in hits)
    d.loc[d.A == 1, ["Y1", "Y2"]] = 0.0
    r = fit(d, SDR, horizons=[1, 2])
    assert {(h.horizon, h.visit) for h in r.estimates[A]._event_hits} == {(1, 1), (2, 1), (2, 2)}


def test_cluster_units():
    d = sample(6)
    d["g"] = np.arange(600) // 5
    d["A"] = d.g % 2
    d["Y2"] = np.maximum(d.Y1, (d.g % 10 == 0) * 1.0)
    d.loc[d.g < 2, "wt"] = 0.0
    r = fit(d, SDR, options={"id": "g"})
    assert r.estimates[A]._event_hits
    b = r.estimates[I]
    assert b.n_clusters <= 120 and b.supplies_inference
    assert b.deciding[0].deciding_df <= 117 < b.deciding[0].row_count
    d.loc[d.g == 3, "Y2"] = 1.0
    assert not fit(d, SDR, options={"id": "g"}).estimates[A]._event_hits


def test_weights_design(monkeypatch):
    from cleverly import ReplicateDesign

    d = sample(6)
    d["g"] = np.arange(600) % 20
    d["S"] = d.g // 10
    cols = tuple(f"jk{i}" for i in range(20))
    for i, col in enumerate(cols):
        d[col] = np.where(i // 10 != d.S, 1.0, (d.g != i) * 10 / 9)
    options = {"id": "g", "replicates": ReplicateDesign(columns=cols, type="JKn", strata="S")}
    r = fit(d, SDR, options=options)
    assert r.estimates[A]._event_hits and r.estimates[I].replicate is not None
    # The replicate variance comes after the coefficients, so each route withholds again.
    from cleverly.longitudinal import estimator

    def routes(result):
        return (
            result,
            result.repeats[0],
            estimator._refit_bound(result, result.repeats[0], (0.1, 0.9)),
        )

    items = routes(r)
    monkeypatch.setattr(estimator, "_msm_event_hits", lambda *args: [])
    for item, old in zip(items, routes(fit(d, SDR, options=options)), strict=True):
        a, before = item.estimates[A], old.estimates[A]
        assert before.supplies_inference and a.inference == "constant_node_plugin"
        assert [h[:4] for h in a._event_hits] == [("a", None, 2, 2)]
        assert a.variance == before.variance and a.plugin_interval == before.ci
        assert item.estimates[I].supplies_inference


@pytest.mark.parametrize("engine", [SDR, IPSI])
def test_late_certainty_counts_no_early_events(engine):
    d = sample(6)
    d.loc[d.A == 1, "Y2"] = 1.0
    assert 0 < d.Y1[d.A == 1].mean() < 1
    early, late = fit(d, engine).estimates[A]._event_hits
    assert (early.visit, late.visit) == (1, 2) and early.all_events and late.all_events
    assert "predicted to have the event" in early.sentence()
    assert "had the event" in late.sentence()


def test_recoding(monkeypatch):
    from cleverly import _model_scope

    d = sample(6)
    for scale in (1.0, 1e8, 1e-8):
        for eps in (0.0, 0.001):
            x = np.array([[1.0, scale], [1.0, -eps * scale]])
            for order in ([0, 1], [1, 0]):
                matrix = x[:, order]

                def basis(label, horizon, frame, m=matrix):
                    return np.tile(m[int(label == "b")], (len(frame), 1))

                r = fit(d, SDR, basis=basis)
                for e, v in zip(r.estimates.values(), np.linalg.inv(matrix)[:, 0], strict=True):
                    assert bool(e._event_hits) == (abs(v) > 1e-14)
    old = _model_scope._row_support

    def unresolved(*args):
        groups, loaded, failed = old(*args)
        return groups, loaded, np.ones_like(failed)

    monkeypatch.setattr(_model_scope, "_row_support", unresolved)
    e = fit(d, SDR).estimates[I]
    assert e._event_hits[0].unresolved and not e.supplies_inference


def test_mass_and_tilt():
    d = sample(6)

    def subgroup(label, horizon, frame):
        return design(label, horizon, frame) * np.asarray(frame["W"])[:, None]

    assert fit(d, SDR, basis=subgroup).estimates[A]._event_hits

    def mass(label, horizon, frame):
        return np.full(len(frame), float(horizon == 1))

    assert not fit(d, SDR, horizons=[1, 2], mass=mass).estimates[A]._event_hits
    assert fit(d, IPSI, delta=1e-12).estimates[A]._event_hits


def test_split_union():
    from dataclasses import replace

    from cleverly.inference.influence import median_estimates, with_precedent_status
    from cleverly.inference.results import as_reported

    a = fit(sample(6), SDR).estimates[A]
    b = fit(sample(0), SDR).estimates[A]
    other = replace(a, _event_hits=(a._event_hits[0]._replace(visit=1, unresolved=True),))
    for parts in ([b, b, a], [a, b, other]):
        m = median_estimates(with_precedent_status([{A: p} for p in parts]))[A]
        assert not m.supplies_inference
        assert m._event_hits == a._event_hits + (() if parts[0] is b else other._event_hits)
        assert as_reported(a, m)._event_hits == m._event_hits
    assert not b._event_hits


def three(label, horizon, frame):
    v = np.asarray(frame["W"])
    return np.column_stack(
        (np.full(len(v), float(label == "a")), (label == "b") * v, (label == "b") * (1 - v))
    )


def test_bootstrap(monkeypatch):
    from cleverly.longitudinal import estimator

    args = {"terms": ("a", "b1", "b0"), "basis": three, "simultaneous": True, "n_bootstrap": 12}
    r = fit(sample(6), SDR, **args)
    monkeypatch.setattr(estimator, "_msm_event_hits", lambda *args: [])
    old = fit(sample(6), SDR, **args)
    assert r.bootstrap.n_failed == old.bootstrap.n_failed == 0
    for name, v in r.bootstrap.draws.items():
        np.testing.assert_array_equal(v, old.bootstrap.draws[name])
    assert not r.estimates[A].supplies_inference
    for band in (r.simultaneous, r.bootstrap_band):
        assert set(band.bands) == set(r.estimates) - {A}


def test_readers():
    from matplotlib import pyplot as plt

    from cleverly.exceptions import CapabilityError
    from cleverly.inference import Transform
    from cleverly.longitudinal.estimator import _fitted_replay_matches, _refit_bound

    r = fit(sample(6), SDR)
    a = r.estimates[A]
    for key in ("std_error", "ci", "pvalue"):
        with pytest.raises(CapabilityError):
            getattr(a, key)
    note = a.to_dict()["event_free_visits"]
    for detail in ("short", "full"):
        assert sum(x.text.count(note) for x in r.summary(detail=detail).notes) == 1
    fig = r.plot()
    try:
        bars = [c for c in fig.axes[0].collections if c.get_gid() == "cleverly-interval"]
        assert sum(len(c.get_segments()) for c in bars) == 1
    finally:
        plt.close(fig)
    mapped = r.contrast(lambda x: x.sum(), [I, A], transform=Transform.log())
    assert mapped._event_hits == a._event_hits and not mapped.supplies_inference
    np.testing.assert_array_equal(r.covariance(), loads(dumps(r)).covariance())
    draw = r.repeats[0]
    assert _fitted_replay_matches(r, draw, _refit_bound(r, draw, r.config.g_bounds))
    bounds = (0.1, 0.9)
    new = _refit_bound(r, draw, bounds)
    fresh = fit(sample(6), SDR, g_bounds=bounds)
    assert new.estimates[A]._event_hits == fresh.estimates[A]._event_hits


def test_exclusions(monkeypatch):
    from dataclasses import replace

    from cleverly.exceptions import CapabilityError, DataError, LongitudinalError
    from cleverly.longitudinal import LTMLE, msm

    d = sample(1, weighted=True)
    assert not fit(d, LTMLE).estimates[A]._event_hits
    with pytest.raises(CapabilityError):
        fit(d[d.wt > 0].reset_index(drop=True), LTMLE)
    with pytest.raises((DataError, CapabilityError)):
        fit(d, SDR, basis=lambda l, h, f: np.ones((len(f), 2)))
    with pytest.raises(LongitudinalError):
        fit(panel(205).assign(B=lambda x: x.B * 0), SDR)
    solve = msm.solve_projection
    monkeypatch.setattr(msm, "solve_projection", lambda *a: replace(solve(*a), converged=False))
    with pytest.raises(CapabilityError, match="converge"):
        fit(d, SDR, link="logit")


def test_training_only_and_resample(monkeypatch):
    from cleverly.longitudinal import estimator

    d = sample(6)
    d.loc[d.index[(d.A == 1) & (d.Y1 == 0)][0], "Y2"] = 1.0
    r = fit(d, SDR, folds=5)
    assert not r.estimates[A]._event_hits
    rows = (d.A == 1) & (d.Y1 == 0) & (d.Y2 == 1)
    assert rows.sum() == 1
    assert any(not rows.iloc[train].any() for train, _ in r.repeats[0].folds)
    calls = []
    original = estimator._msm_event_hits

    def record(*args):
        hits = original(*args)
        calls.append(bool(hits))
        return hits

    monkeypatch.setattr(estimator, "_msm_event_hits", record)
    r = fit(d, SDR, n_bootstrap=12)
    assert not r.estimates[A]._event_hits
    assert not calls[0] and any(calls[1:])
    assert np.isfinite(r.bootstrap.draws[A]).all()


def test_also_level(monkeypatch):
    from cleverly.longitudinal import estimator

    monkeypatch.setattr(estimator, "_level_details", lambda *args: ("level witness",))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = fit(sample(6), SDR)
    assert any("level witness" in str(w.message) for w in caught)
    a = r.estimates[A]
    assert a._event_hits and not a.supplies_inference
    assert not r.contrast(lambda x: x[0], [A]).supplies_inference


@pytest.mark.parametrize("engine", [SDR, IPSI])
def test_unchanged(monkeypatch, engine):
    from cleverly.longitudinal import estimator

    def run(i):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            result = fit(sample(i), engine, tilt=True)
        return result, [(w.category, str(w.message)) for w in log]

    new = [run(i) for i in (0, 6)]
    monkeypatch.setattr(estimator, "_msm_event_hits", lambda *args: [])
    for (r, log), i in zip(new, (0, 6), strict=True):
        old, prior = run(i)
        if i == 0:
            assert log == prior
        for name, item in r.estimates.items():
            before = old.estimates[name]
            assert item.influence_curve.tobytes() == before.influence_curve.tobytes()
            assert (item.psi, item.plugin_std_error) == (before.psi, before.plugin_std_error)
            if not i or name == I:
                assert item.to_dict() == before.to_dict() and item.support == before.support


def test_other_routes(monkeypatch):
    from cleverly.longitudinal import LTMLE, Repeated, estimator

    d = sample(0)

    def controls():
        return [
            fit(d, SDR, outcome="Y2", horizons=None),
            fit(d, SDR, outcome=Repeated(["Y1", "Y2"])),
            fit(d, SDR, msm=False),
            fit(d, LTMLE),
            fit(d, LTMLE, survival_model="hazard", targeting="one_step"),
        ]

    results = controls()
    monkeypatch.setattr(estimator, "_msm_event_hits", lambda *args: [])
    for r, old in zip(results, controls(), strict=True):
        assert r.fit_warnings == old.fit_warnings
        for name, item in r.estimates.items():
            assert not item._event_hits
            assert item.to_dict() == old.estimates[name].to_dict()
            assert item.influence_curve.tobytes() == old.estimates[name].influence_curve.tobytes()


def test_cluster_diagnostic(monkeypatch):
    from cleverly.longitudinal import estimator

    d = sample(6)
    d["g"] = np.arange(len(d)) % 20
    d["wt"] = 1 + d.W

    def run():
        return fit(d, SDR, options={"id": "g"})

    result = run()
    a = result.estimates[A]
    monkeypatch.setattr(estimator, "_msm_event_hits", lambda *args: [])
    prior = run()
    old = prior.estimates[A]
    assert (
        result.contrast(lambda x: x.sum(), [I, A]).plugin_interval
        == prior.contrast(lambda x: x.sum(), [I, A]).ci
    )
    assert not a.supplies_inference and old.reference_df is not None
    assert a.variance == old.variance and a.plugin_interval == old.ci


def test_ratio_and_transform():
    from cleverly.inference import Transform
    from cleverly.inference.results import ratio_contrast, transform_estimate

    r = fit(sample(6), SDR, basis=three, terms=("a", "b1", "b0"))
    first = r.estimates[A]
    for derived in (
        ratio_contrast(r.estimates, A, "msm_regimen[b1]", n=r.n, name="ratio"),
        transform_estimate(first, Transform.log(), cluster=None),
    ):
        assert derived._event_hits == first._event_hits and not derived.supplies_inference
    assert not fit(sample(6), IPSI, delta=1.0).estimates[A].supplies_inference


def test_hit_beside_stored_pair():
    """A paid difference cannot give its interval to a contrast with an event hit."""
    from .test_constant_level import _level_pair

    fit, paid = _level_pair()
    names = [part.name for part in paid.components]
    hit = _EventHit("a", None, 1, 1, False, False)

    def difference(estimates):
        return smooth_contrast(
            estimates, lambda p: p[0] - p[1], names, gradient=lambda p: [1.0, -1.0], n=fit.n
        )

    assert difference(fit.estimates).supplies_inference
    marked = dict(fit.estimates)
    marked[names[0]] = replace(marked[names[0]], _event_hits=(hit,))
    held = difference(marked)
    assert held._event_hits == (hit,) and not held.supplies_inference
