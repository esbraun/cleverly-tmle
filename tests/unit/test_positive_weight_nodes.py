"""A fitted observation of zero mass cannot supply variation at a longitudinal node."""

from __future__ import annotations

import pickle
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.data.replicates import ReplicateDesign, replicate_df
from cleverly.exceptions import CapabilityError, DataWarning, LongitudinalError
from cleverly.interventions import Incremental
from cleverly.learners import GLM
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    LongitudinalData,
    SequentialGComputation,
    SequentialIPW,
)
from cleverly.longitudinal import sequential as seq
from cleverly.longitudinal.estimator import longitudinal_truncation_curve
from cleverly.msm import MSM
from cleverly.riesz import AnalyticRepresenter
from cleverly.utils.bounds import OutcomeFloor
from cleverly.validation.longitudinal import _longitudinal_nuisances
from tests.discrete_law_longitudinal import CellMeans
from tests.unit.test_boundary_node_variance import _loading

ARMS = {"a": 1, "b": 0}
PANEL = {"outcome": ["Y1", "Y2"], "treatment": "A", "baseline": ["W"], "weights": "wt"}


def _sample() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    w, a = rng.integers(0, 2, (2, 600))
    wt = (rng.random(600) >= 0.2).astype(float)
    first = rng.random(600) < 0.2
    last = first | (rng.random(600) < np.where(a, 0.01, 0.20))
    return pd.DataFrame(
        {"W": w, "A": a, "wt": wt, "Y1": first.astype(float), "Y2": last.astype(float)}
    )


class _CopyTreatment(LogisticRegression):
    """Fit A from W as usual. At visit two B copies A exactly."""

    def predict_proba(self, X: Any) -> np.ndarray:
        if X.shape[1] == 1:
            return super().predict_proba(X)
        a = np.asarray(X)[:, -1]
        return np.column_stack((1 - a, a))


@pytest.mark.parametrize("multinode", [False, True])
@pytest.mark.parametrize("cutoff", [2, 1, 0])
def test_hazard_reads_levels_only_at_positive_weight(multinode: bool, cutoff: int) -> None:
    x = _sample()
    x.loc[x.A == 1, ["Y1", "Y2"]] = 0.0
    x["W"] *= 1.0
    x.loc[x.wt == 0, "W"] = 2
    panel = dict(PANEL)
    if multinode:
        x["B"] = x.A.where(x.Y1 == 0)
        panel["treatment"] = ["A", "B"]

    def treat(h: Any) -> Any:
        return 1.0 * (h["W"] > cutoff)

    rule = DynamicRegimen("r", (treat,) * (2 if multinode else 1), rule_kind="known")
    result = LTMLE(
        {"r": rule},
        n_folds=2,
        repeats=2,
        random_state=0,
        horizons=[2],
        survival_model="hazard",
        outcome_learner=LinearRegression(),
        treatment_learner=_CopyTreatment() if multinode else LogisticRegression(),
    ).fit(x, **panel)
    estimate = next(iter(result.estimates.values()))
    if cutoff == 0:
        assert estimate.inference == "constant_node_plugin"
    else:
        assert estimate.psi == pytest.approx(0.34494, abs=5e-6)
        assert estimate.plugin_std_error == pytest.approx(0.031658, abs=1e-6)
        assert estimate.inference == "influence_curve"


def _est(cls: Any, **options: Any) -> Any:
    args = {
        "n_folds": 1,
        "random_state": 0,
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
        "horizons": [2],
        "simultaneous": False,
        "reference": "b",
    }
    return cls(ARMS, **(args | options))


def _status(result: Any) -> dict[str, Any]:
    return {
        k: (e.inference, e.node is not None, e.support.label, e.supplies_inference)
        for k, e in result.estimates.items()
    }


def _law() -> pd.DataFrame:
    rows = [
        (w, a, float(i < 5), float(i < (5 if a else 9)), 1.0)
        for w in range(2)
        for a in range(2)
        for i in range(25)
    ]
    rows.extend((w, 1, 0.0, 1.0, 0.0) for w in range(2))
    return pd.DataFrame(rows, columns=["W", "A", "Y1", "Y2", "wt"])


@pytest.mark.parametrize("cls", [LTMLE, SDR])
@pytest.mark.parametrize("reference", ["a", "b"])
def test_exact_law(cls: Any, reference: str) -> None:
    d = _law()
    est = _est(
        cls,
        reference=reference,
        outcome_learner=CellMeans(),
        treatment_learner=CellMeans(),
        pseudo_learner=CellMeans(),
    )
    with pytest.warns(DataWarning):
        r = est.fit(d, **PANEL)
    assert _status(r) == _status(est.fit(d[d.wt > 0].reset_index(drop=True), **PANEL))
    a, b = r["risk_regimen[a @ t=2]"], r["risk_regimen[b @ t=2]"]
    diff = list(r.estimates.values())[-1]
    sign = 1 if reference == "b" else -1
    assert [a.psi, b.psi, diff.psi] == pytest.approx([0.2, 0.36, -0.16 * sign], abs=1e-10)
    for e in (a, b, diff):
        assert abs(np.mean(e.influence_curve)) < 1e-12
    np.testing.assert_allclose(
        diff.influence_curve, sign * (a.influence_curve - b.influence_curve), atol=1e-12, rtol=0
    )
    fit = r.fits["a @ t=2"]
    step = next(s for s in fit.steps if s.time == 2)
    live = step.trained_on & (fit.obs_weights > 0)
    assert live.sum() == 40 and step.trained_on.sum() == 42
    np.testing.assert_allclose(step.pseudo_outcome[live] - step.initial[live], 0, atol=1e-12)
    assert b.node is None and b.supplies_inference
    for e in (a, diff):
        assert e.plugin_std_error > 0
        if cls is LTMLE:
            assert e.node.node_variance > 0
            assert e.node.node_variance == pytest.approx(
                np.sum(_loading(r, "a @ t=2", 2) ** 2) / len(d) ** 2, rel=1e-12
            )
            assert e.ci[0] < e.psi < e.ci[1] and 0 <= e.pvalue <= 1
        else:
            assert e.inference == "constant_node_plugin" and e.node is None
            for field in ("std_error", "ci", "pvalue"):
                with pytest.raises(CapabilityError):
                    getattr(e, field)


@pytest.mark.parametrize("ruled", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
def test_target_and_initial_use_the_same_observations(ruled: bool, bounded: bool) -> None:
    bound = (
        seq.NodeBound(0.25, 0.75, 1.0, (0.25, 0.75), seq.OutcomeScaler.identity())
        if bounded
        else None
    )

    def solve(y: list[float], q: list[float], mass: float = 0.0) -> Any:
        target, initial = np.array(y), np.array(q)
        if bounded:
            target, initial = 0.25 + 0.5 * target, 0.25 + 0.5 * initial
        fit = seq._fluctuate_node(
            target,
            initial,
            np.array([1.0, 1.0, 0.0]),
            np.ones(3, bool),
            obs_weights=np.array([1.0, 1.0, mass]),
            label="a",
            time=1,
            floor=OutcomeFloor(0.001, 0.999),
            max_iter=100,
            tol=1e-9,
            bound=bound,
            step_bound=0.5 if ruled else None,
        )
        if fit.converged and fit.n_iter == 0:
            np.testing.assert_array_equal(fit.targeted.observed, initial)
        return fit

    for y, q in [
        ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.4]),
        ([1.0, 1.0, 0.0], [1.0, 1.0, 0.6]),
    ]:
        fit = solve(y, q)
        assert fit.n_iter == 0 and fit.rooted and fit.converged
    # A positive observation with zero clever weight still counts.
    for fit in (
        solve([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 1e-12),
        solve([0.0, 0.0, 1.0], [0.0, 0.2, 0.4]),
    ):
        if bounded:
            assert not fit.converged and fit.failure == "bound_excludes_data"
        else:
            assert fit.n_iter > 0
    assert solve([0.0, 1.0, 1.0], [0.2, 0.2, 0.4]).n_iter > 0
    for value in (0.4, np.nextafter(1.0, 0.0), -1.0, 2.0):
        assert seq.constant_target(np.full(3, value), np.ones(3, bool)) is None
    assert seq.constant_target(np.zeros(3), np.zeros(3, bool)) is None


@pytest.mark.parametrize("cls", [LTMLE, SDR, SequentialIPW, SequentialGComputation])
@pytest.mark.parametrize("case", ["two", "competing", "tiny", "cluster"])
def test_deletion(cls: Any, case: str) -> None:
    d = _sample()
    kw: dict[str, Any] = PANEL.copy()
    if case == "two":
        d.loc[(d.A == 0) & (d.Y1 == 0) & (d.wt > 0), "Y2"] = 0.0
    if case == "competing":
        d["D1"] = 0.0
        d["D2"] = ((d.Y2 == 0) & (np.random.default_rng(3).random(len(d)) < 0.15)).astype(float)
        kw["outcome"] = {"y": ["Y1", "Y2"], "d": ["D1", "D2"]}
    if case == "tiny":
        d.loc[d.index[(d.A == 1) & (d.Y1 == 0) & (d.wt > 0)][0], "wt"] = 1e-12
    if case == "cluster":
        d["g"] = np.arange(len(d)) // 50
        d.loc[d.g == 3, "wt"] = 0.0
        kw["id"] = "g"
    est = (
        _est(cls, horizons=[1, 2])
        if cls in (LTMLE, SDR)
        else cls(ARMS, reference="b", horizons=[1, 2], random_state=0)
    )
    r = est.fit(d, **kw)
    assert _status(r) == _status(est.fit(d[d.wt > 0].reset_index(drop=True), **kw))
    assert any(2 in seq.constant_nodes(f) for f in r.fits.values() if f.regimen.label == "a")


def test_ht_end_of_study() -> None:
    d = _sample()
    d.loc[(d.A == 1) & (d.wt > 0), "Y2"] = 0.0
    kw = dict(PANEL, outcome="Y2", treatment=["A"])
    est = SequentialIPW(ARMS, reference="b", normalization="horvitz_thompson")
    r = est.fit(d, **kw)
    assert _status(r) == _status(est.fit(d[d.wt > 0].reset_index(drop=True), **kw))
    assert seq.constant_nodes(r.fits["a"]) == (1,)


def _design(label: str, horizon: int, frame: Any) -> np.ndarray:
    return np.column_stack((np.ones(len(frame)), np.full(len(frame), float(label == "a"))))


@pytest.mark.parametrize("cls", [LTMLE, SDR])
@pytest.mark.parametrize("folds", [1, 5])
def test_pooled_refusal_reads_all_followers(cls: Any, folds: int) -> None:
    d = _sample()
    est = _est(
        cls,
        n_folds=folds,
        reference=None,
        msm=MSM(design=_design, terms=("intercept", "a"), design_kind="known"),
    )
    r = est.fit(d, **PANEL)
    assert len(r.estimates) == 2
    if cls is LTMLE:
        with pytest.raises(
            CapabilityError,
            match=r"every follower of regimen\(s\) \['a'\] holds one outcome value, 0 or 1, at time 2",
        ):
            est.fit(d[d.wt > 0].reset_index(drop=True), **PANEL)
    if folds == 1:
        assert next(iter(r.estimates.values())).supplies_inference
        assert list(r.estimates.values())[1].inference == (
            "separated_score_plugin" if cls is LTMLE else "constant_node_plugin"
        )
        if cls is SDR:
            # Only zero-weight rows supplied second events under a.
            slope = r.estimates["msm_regimen[a]"]
            assert [hit[:4] for hit in slope._event_hits] == [("a", None, 2, 2)]
            live = d.assign(wt=1.0)
            assert est.fit(live, **PANEL).estimates["msm_regimen[a]"].inference == "influence_curve"


@pytest.mark.parametrize("cls", [LTMLE, SDR])
def test_folds_and_saved_steps(cls: Any) -> None:
    d = _sample()
    d.loc[:19, "wt"] = 0.0
    est = _est(cls, n_folds=3)
    r = est.fit(d, **PANEL)
    owner = r.folds.assignment
    followers = (d.A == 1) & (d.Y1 == 0)
    held = owner == owner[0]
    assert (followers & held & (d.wt > 0)).sum() == 65
    partial = d.copy()
    partial.loc[followers & (held | (d.wt == 0)), "Y2"] = 1.0
    sparse = est.fit(partial, **PANEL)
    name = "risk_regimen[a @ t=2]"
    assert sparse[name].psi == pytest.approx(0.5288146 if cls is LTMLE else 0.5284387, abs=1e-7)
    assert sparse[name].supplies_inference
    assert sparse.fits["a @ t=2"].steps[-1].constant_folds == (1,)
    empty = est.fit(d.assign(wt=d.wt * ~held), **PANEL)
    assert np.array_equal(owner, empty.folds.assignment)
    for keep in (held, d.A == 0, ~followers):
        with pytest.raises(LongitudinalError):
            est.fit(d.assign(wt=d.wt * keep), **PANEL)
    repeated = _est(cls, n_folds=3, repeats=2).fit(d, **PANEL)
    # Only the first partition holds all late events in one validation fold.
    first = repeated.repeats[0].folds.assignment
    one_draw = d.copy()
    one_draw.loc[followers & ((first == 0) | (d.wt == 0)), "Y2"] = 1.0
    split = _est(cls, n_folds=3, repeats=2).fit(one_draw, **PANEL)
    assert [draw.fits["a @ t=2"].steps[-1].constant_folds for draw in split.repeats] == [(1,), ()]
    saved = pickle.loads(pickle.dumps(repeated))
    assert _status(saved) == _status(repeated)
    for draw in saved.repeats:
        assert draw.fits["a @ t=2"].steps[-1].constant_folds == (1, 2, 3)
    fit = r.fits["a @ t=2"]
    step = fit.steps[-1]
    assert step.regression_target is not None
    changed = replace(step, pseudo_outcome=np.full(len(d), 0.4))
    assert seq.constant_nodes(replace(fit, steps=(changed,))) == (2,)
    assert seq.constant_nodes(replace(fit, steps=(replace(changed, regression_target=None),))) == ()


@pytest.mark.parametrize("cls", [LTMLE, SDR])
def test_saved_consumers(cls: Any) -> None:
    d = _sample()
    d["g"] = np.arange(len(d)) // 10
    d.loc[d.g < 2, "wt"] = 0.0
    est = _est(cls, horizons=[1, 2], simultaneous=True, g_bounds=(0.01, 1.0))
    r = pickle.loads(pickle.dumps(est.fit(d, id="g", **PANEL)))
    key = "a @ t=2"
    a, b = "risk_regimen[a @ t=2]", "risk_regimen[b @ t=2]"
    risk = r.curve(scale="risk")
    row = risk[(risk.regimen == "a") & (risk.time == 2)].iloc[0]
    assert row.psi == r[a].psi
    assert np.isfinite(row.ci_lower) == (cls is LTMLE)
    assert np.isfinite(row.ci_upper) == (cls is LTMLE)
    for part in r["ate_regimen[a vs b @ t=2]"].components:
        level = r[part.name]
        assert part.inference == level.inference
        assert part.support.label == level.support.label
    fit = r.fits[key]
    (cell,) = seq.boundary_cells(fit)
    assert cell.rows.sum() == 175 and d.g[cell.rows].nunique() == 57
    assert any(
        o.regimen == "a" and o.time == 2 and not o.folds
        for o in _longitudinal_nuisances(r).omissions
    )
    assert r.validate() is not None and r.summary() is not None
    assert a not in r.simultaneous.bands and b in r.simultaneous.bands
    if cls is LTMLE:
        with pytest.raises(CapabilityError, match="boundary-node"):
            r.covariance([a, b])
    else:
        assert r.covariance([a, b]).shape == (2, 2)
    for names in ([a, b], [b, a]):
        diff = r.contrast(lambda x: x[0] - x[1], names, gradient=lambda x: np.array([1.0, -1.0]))
        assert diff.psi == pytest.approx(r[names[0]].psi - r[names[1]].psi)
        assert diff.supplies_inference == (cls is LTMLE)
        if cls is LTMLE:
            assert diff.node.node_variance == pytest.approx(
                np.sum(_loading(r, key, 2) ** 2) / len(d) ** 2
            )
    replay = longitudinal_truncation_curve(r, [(0.01, 1.0)])
    np.testing.assert_allclose(
        replay["psi"], [e.psi for e in r.estimates.values()], atol=1e-12, rtol=0
    )
    plt = pytest.importorskip("matplotlib.pyplot")
    fig = r.plot(scale="risk")
    assert fig.axes
    plt.close(fig)


def test_riesz_cross_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.riesz import longitudinal as adapter

    d = _sample()
    d.loc[(d.A == 1) & (d.wt > 0), "Y2"] = 0.0
    study = CausalStudy(
        d, design=LongitudinalTreatment(outcome="Y2", treatment=["A"], baseline=["W"], weights="wt")
    )
    seen = []
    original = adapter._constant_node

    def record(*args: Any) -> Any:
        value = original(*args)
        seen.append(value)
        return value

    monkeypatch.setattr(adapter, "_constant_node", record)
    r = study.identify(RegimeMean({"a": (1,)})).estimate(
        method="riesz_tmle",
        representer=AnalyticRepresenter(),
        submodel="weighted",
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        pseudo_learner=LinearRegression(),
        n_folds=2,
        random_state=3,
        simultaneous=False,
    )
    assert seen[0].n_iter == 0
    assert next(iter(r.estimates.values())).psi == 0.0


def test_incremental_training_and_repeated_outcome() -> None:
    from cleverly.longitudinal import Repeated

    d = _sample()
    d["B"] = np.random.default_rng(3).integers(0, 2, len(d))
    d.loc[(d.A == 1) & (d.B == 1) & (d.wt > 0), "Y2"] = 0.0
    d.loc[(d.A == 1) & (d.B == 1) & (d.wt == 0), "Y2"] = 1.0
    kw = dict(PANEL, outcome=Repeated(["Y1", "Y2"]), treatment=["A", "B"])
    for est in (
        _est(LTMLE, n_folds=2),
        IPSI(
            {"a": 1, "b": Incremental(1.0)},
            reference="b",
            n_folds=2,
            random_state=0,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            horizons=[2],
        ),
    ):
        r = est.fit(d, **kw)
        assert r.fits["a @ t=2"].steps[-1].constant_folds == (1, 2)
        assert _status(r) == _status(est.fit(d[d.wt > 0].reset_index(drop=True), **kw))


@pytest.mark.parametrize("empty", [False, True])
def test_refits_read_their_own_column(monkeypatch: pytest.MonkeyPatch, empty: bool) -> None:
    d = _sample()
    event = (d.A == 1) & (d.Y1 == 0) & (d.Y2 == 1)
    d.loc[event, "W"] = [0, 1]
    d["group"] = np.where(event, 0, 1 + np.arange(len(d)) % 39)
    d["st"] = d.group // 2
    cols = tuple(f"r{i}" for i in range(38 if empty else 40))
    original = LTMLE.refit
    seen = []

    def record(self: Any, data: Any, *args: Any, **kw: Any) -> Any:
        r = original(self, data, *args, **kw)
        seen.append((np.sum(data.weights > 0), next(iter(r.estimates.values()))))
        return r

    monkeypatch.setattr(LTMLE, "refit", record)
    results = []
    for scale in (1.0, 1000.0):
        d["wt"] = np.where((d.st == 19) & empty, 0.0, scale)
        for j, col in enumerate(cols):
            d[col] = d.wt * np.where(d.group == j, 0, np.where(d.st == j // 2, 2, 1))
        data = LongitudinalData.from_frame(
            d,
            **PANEL,
            id="group",
            replicates=ReplicateDesign(columns=cols, type="JKn", strata="st"),
        )
        assert replicate_df(data.replicates) == len(cols) // 2
        for route in ("linearized", "refit"):
            seen.clear()
            est = LTMLE(
                ARMS,
                reference="b",
                random_state=0,
                n_folds=1,
                simultaneous=False,
                outcome_learner=GLM(family="binomial"),
                treatment_learner=GLM(family="binomial"),
                replicate_variance=route,
                horizons=[2],
            )
            r = est.fit(data)
            assert all(e.inference == "influence_curve" for e in r.estimates.values())
            results.append([(e.psi, e.plugin_std_error) for e in r.estimates.values()])
            if route == "refit":
                assert len(seen) == len(cols)
                count, e = seen[0]
                assert count == (568 if empty else 598)
                assert e.inference == "unmeasured_estimand_plugin" and e.node is not None
                assert e.psi == pytest.approx(0.19626830 if empty else 0.19699437, abs=1e-8)
            else:
                assert not seen
    np.testing.assert_allclose(results[:2], results[2:], rtol=1e-10, atol=1e-12)


def test_joint_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.learners.torch import TDTransformer
    from cleverly.longitudinal import joint
    from tests.unit._joint_seam_support import REGIMENS, fit_kwargs, shipped_stub, simulate

    d = simulate(1500, n_nodes=3, seed=4)
    d["wt"] = (d.Y1 != 1).astype(float)
    kw = dict(fit_kwargs(3), weights="wt")
    settings = {"n_folds": 3, "horizons": (1,), "random_state": 7}
    shipped = LTMLE(REGIMENS, **settings, outcome_learner=GLM(), treatment_learner=GLM()).fit(
        d, **kw
    )
    overwritten: list[int] = []
    monkeypatch.setattr(
        joint, "fit_networks", shipped_stub(shipped, constant_value=0.3, overwritten=overwritten)
    )
    original = joint.stack_cell
    checked = []

    def record(
        data: Any, plan: Any, horizon: int, network: Any, recursion: Any, **kwargs: Any
    ) -> Any:
        for candidate in (network, recursion):
            assert candidate.constant_folds[1] == (1, 2, 3)
            np.testing.assert_array_equal(candidate.initial[1], 0.0)
        checked.append(plan.label)
        return original(data, plan, horizon, network, recursion, **kwargs)

    monkeypatch.setattr(joint, "stack_cell", record)
    LTMLE(
        REGIMENS,
        **settings,
        joint_learner=TDTransformer(),
        joint_initial="stack",
        outcome_learner=GLM(),
    ).fit(d, **kw)
    assert checked and sum(overwritten) > 0


def test_policy_support_before_constant() -> None:
    from tests.unit import test_longitudinal_policy_plumbing as policy

    d = policy._r11_frame(1)
    d["wt"] = 1.0
    d.loc[d.index[-1], "wt"] = 0.0
    for folds in (1, 2):
        with pytest.raises(
            LongitudinalError,
            match="puts probability on 'standard' at time 2, but no unit of positive weight",
        ):
            LTMLE({"p": policy._r11_plan()}, **policy._raising(n_folds=folds, random_state=0)).fit(
                d, **policy.COLUMNS, weights="wt"
            )


def test_per_arm_and_planned_fits() -> None:
    from cleverly.estimators._nuisance import ConstantFit
    from tests.unit.test_longitudinal_fold_assignments import _cell, _plan, _recursions

    d = _sample()
    d.loc[(d.A == 1) & (d.wt > 0), "Y2"] = 0.0
    kw = dict(PANEL, outcome="Y2", treatment=["A"])
    est = _est(LTMLE, horizons=None, n_folds=2, keep_learners=True)
    r = est.fit(d, **kw)
    plan = _plan(r, "b")
    (both,) = _recursions(r, [_cell(r, plan, arm_nodes=frozenset({1}))], LogisticRegression())
    assert np.all(both.arm_predictions[1][:, 1] == 0.0)
    assert np.all(both.arm_predictions[1][:, 0] > 0.0)
    constants = [
        v
        for k, models in r.fitted_learners.items()
        if k.nuisance == "outcome" and k.regimen == "a"
        for v in models.values()
    ]
    assert len(constants) == 2 and all(isinstance(v, ConstantFit) for v in constants)
    # A bound makes the regression numeric, bypassing the classifier's separate guard.
    est = _est(LTMLE, horizons=None, node_bounds={1: (0.0, 0.9)}, keep_learners=True)
    bounded = est.fit(d, **kw)
    models = [
        v
        for k, items in bounded.fitted_learners.items()
        if k.regimen == "a" and k.node == 1
        for v in items.values()
    ]
    assert models and all(isinstance(v, ConstantFit) for v in models)
    masked = est._planned_fits(LongitudinalData.from_frame(d, **kw))
    positive = est._planned_fits(LongitudinalData.from_frame(d.assign(wt=1.0), **kw))
    assert positive.total_fits == masked.total_fits + 1


@pytest.mark.parametrize("scale,offset", [(1.0, 0.0), (1000.0, 50.0)])
def test_final_outcome_and_carried_interior(scale: float, offset: float) -> None:
    d = _sample()
    d["cost"] = offset + scale * np.where(d.A == 0, d.Y2 + 1.0, np.where(d.wt > 0, 1.2, 2.0))
    r = _est(
        LTMLE,
        horizons=None,
        outcome_learner=LinearRegression(),
        q_bounds=(offset, offset + 3 * scale),
    ).fit(d, **dict(PANEL, outcome="cost", treatment=["A"]))
    assert seq.constant_last_outcome(r.data, r.fits["a"])
    assert seq.constant_nodes(r.fits["a"]) == ()
    assert next(iter(r.estimates.values())).inference == "constant_node_plugin"
    # A constant carried probability strictly inside the interval is still a regression.
    fit = r.fits["a"]
    step = replace(fit.steps[0], regression_target=np.full(len(d), 0.4))
    assert seq.constant_nodes(replace(fit, steps=(step,))) == ()


def test_iteration_limit_on_other_nodes_remains_visible() -> None:
    from cleverly.exceptions import ConvergenceWarning

    d = _sample()
    est = _est(LTMLE, max_iter=1, step_bound=0.0001)
    with pytest.warns(ConvergenceWarning):
        result = est.fit(d, **PANEL)
    assert not result.converged
    assert not result.fits["b @ t=2"].converged
    assert result.fits["a @ t=2"].steps[-1].fluctuation.n_iter == 0
    assert _status(result) == _status(est.fit(d[d.wt > 0].reset_index(drop=True), **PANEL))


def test_each_fold_solve_reads_its_own_positive_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fold-average target solves once per fold, on that fold's rows of positive weight."""
    monkeypatch.setattr(seq, "node_floor", lambda *args, **kwargs: OutcomeFloor(0.001, 0.999))
    owner = np.array([0, 0, 0, 1, 1, 1])
    weights = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    initial = np.array([0.0, 0.0, 0.0, 0.4, 0.4, 0.4])
    node = SimpleNamespace(
        pseudo_outcome=np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0]),
        initial=initial,
        counterfactual=np.ones(6),
        fitted_on=np.ones(6, bool),
        initial_by_arm=None,
    )
    plan = SimpleNamespace(
        label="a",
        folds=SimpleNamespace(assignment=owner, n_folds=2),
        drawn_probability=lambda data: None,
    )
    solved, _ = seq._fold_fluctuations(
        SimpleNamespace(weights=weights, n=6),  # type: ignore[arg-type]
        plan,  # type: ignore[arg-type]
        node,  # type: ignore[arg-type]
        time=1,
        alpha=0.05,
        max_iter=100,
        tol=1e-9,
    )
    assert solved.folds is not None
    constant, varying = solved.folds
    assert constant.n_iter == 0 and constant.epsilon == 0.0
    np.testing.assert_array_equal(solved.targeted.observed[owner == 0], initial[owner == 0])
    assert varying.n_iter > 0
    np.testing.assert_allclose(solved.targeted.observed[owner == 1], 2 / 3, atol=1e-8)


@pytest.mark.parametrize(("model", "hidden"), [("iterated_mean", 1 / 3), ("hazard", 5 / 18)])
def test_rows_without_weight_do_not_merge_two_orders(model: str, hidden: float) -> None:
    """The cuts of the node reach stay where a fit without the rows of weight 0 has them.

    Two groups of rows at risk differ in weight by one part in a billion, and no row of the heavier
    group follows the plan. The weights are scaled to sum to the rows, so rows of weight 0 rescale
    both groups. Rounded on that scale the two orders can meet, and the followers of the lighter
    group then hide that the heavier one has none.
    """
    kept = [
        (
            group % 2,
            arm,
            person % 2 if person else np.nan,
            float(person == 0),
            float(person == 0 or (arm == 0 and person == 1)),
            1.000000001 if person in (2, 4) else 1.0,
        )
        for group in range(39)
        for arm in (0, 1)
        for person in range(6)
    ]
    learners: dict[str, Any] = {"outcome_learner": CellMeans(), "treatment_learner": CellMeans()}
    if model == "iterated_mean":
        learners["pseudo_learner"] = CellMeans()
    found = []
    for extra in (0, 50, 117, 200):
        rows = kept + [(i % 2, 1, 1, 0.0, 1.0, 0.0) for i in range(extra)]
        frame = pd.DataFrame(rows, columns=["W", "A", "B", "Y1", "Y2", "wt"])
        result = LTMLE(
            ARMS,
            reference="b",
            horizons=[2],
            n_folds=1,
            random_state=31,
            simultaneous=False,
            survival_model=model,
            **learners,
        ).fit(frame, outcome=["Y1", "Y2"], treatment=["A", "B"], baseline=["W"], weights="wt")
        estimate = result["risk_regimen[a @ t=2]"]
        assert estimate.psi == pytest.approx(1 / 6, abs=1e-9)
        # The heavier group has no follower, so it can hide its whole mass. That is the third of
        # the arm's weight still at risk, or the third of all rows times the survival 5/6.
        reach = next(
            node.reach for node in estimate.node.loadings.nodes if node.level == estimate.name
        )
        assert reach == pytest.approx(hidden, abs=1e-8)
        found.append(estimate.node.node_variance)
    np.testing.assert_allclose(found[1:], found[0], rtol=1e-9)
