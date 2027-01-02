"""Nonzero witnesses for omissions from hazard targeting and support checks."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.exceptions import CapabilityError, LongitudinalError
from cleverly.interventions import ModifiedPolicy, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal.estimator import _project_fits

RULE = DynamicRegimen("rule", (lambda h: np.asarray(h["W"], int),), rule_kind="known")
ALG = pytest.mark.parametrize("algorithm", ["iterative", "one_step"])
ZERO = "out_of_range_plugin"
BOUND = "separated_score_plugin"
CONSTANT = "constant_node_plugin"


def panel():
    i = np.arange(400)
    d = pd.DataFrame({"W": i // 200, "A": i % 2, "wt": np.ones(400), "cluster": i // 4})
    f = d.A == d.W
    d["Y1"] = (~f & (i % 5 == 0)).astype(float)
    d["Y2"] = np.maximum(d.Y1, ~f & (i % 7 == 0))
    return d


def fit(
    d,
    hz=(1,),
    regs=None,
    algorithm="iterative",
    outcome=None,
    treatment="A",
    later=False,
    weighted=False,
    cluster=False,
    cens=False,
    **kw,
):
    regs = regs or {"rule": RULE}
    opts = {
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
        "outcome_learner": DummyClassifier(strategy="uniform"),
        "treatment_learner": DummyClassifier(strategy="uniform"),
        "pseudo_learner": LinearRegression(),
    }
    if algorithm != "mean":
        opts.update(
            survival_model="iterated_mean" if algorithm == "iter" else "hazard", horizons=list(hz)
        )
    if algorithm not in ("iter", "mean"):
        if not later:
            opts.pop("pseudo_learner")
        opts.update(targeting=algorithm)
    if cens:
        opts.update(censoring_learner=DummyClassifier(strategy="uniform"))
    opts.update(kw)
    return LTMLE(regs, reference=list(regs)[-1], **opts).fit(
        d,
        outcome=outcome or [f"Y{k}" for k in range(1, max(hz) + 1)],
        treatment=treatment,
        baseline=["W"],
        weights="wt" if weighted else None,
        id="cluster" if cluster else None,
        censoring=["C1", "C2"] if cens else None,
        time_varying=[[], ["L"]] if later else None,
    )


def risk(r, t=1, name="rule"):
    return r.estimates[f"risk_regimen[{name} @ t={t}]"]


def withheld(e, value, status=ZERO):
    assert e.psi == (value if value in (0, 1) else pytest.approx(value))
    assert e.inference == status
    with pytest.raises(CapabilityError):
        _ = e.ci


@ALG
@pytest.mark.parametrize("unreceived", [True, False])
def test_t1_no_event(algorithm, unreceived):
    """Dropping limits or skipping held levels exposes a positive risk."""
    d = panel()
    if unreceived:
        d.loc[d.W == 1, "A"] = 0
        d.loc[d.W == 0, "Y1"] = 0
        d.loc[1:99:2, "A"] = 1
        d.loc[1:99:2, "Y1"] = 1
        d.loc[d.W == 1, "Y1"] = 0
    regs = {"rule": RULE, "control": 1}
    other = fit(d, regs=regs, algorithm="iter")
    opts = {"stopping": "scaled_var", "iterate": "best"}
    if algorithm == "iterative":
        opts["step_bound"] = 1.0
    r = fit(d, regs=regs, algorithm=algorithm, **opts)
    e = risk(r)
    withheld(e, 0)
    assert e.psi == risk(other).psi
    if not unreceived:
        assert e.plugin_std_error == pytest.approx(risk(other).plugin_std_error)
    assert r.fits["rule @ t=1"].hazard.converged
    assert [e.inference for e in r.estimates.values()] == [
        e.inference for e in other.estimates.values()
    ]


def full(censored=False):
    d = panel()
    rows = np.random.default_rng(1).permutation(np.flatnonzero(d.A == d.W))
    d.loc[rows[: 20 if censored else 160], "Y1"] = 1
    d.loc[rows, "Y2"] = 1
    if censored:
        d["C1"] = d["C2"] = 1
        d.loc[rows[20:160], "C2"] = 0
        d.loc[rows[20:160], "Y2"] = np.nan
    return d


@ALG
def test_t2_full(algorithm):
    """Even a held cell or an initial score of zero cannot certify an interval."""
    for cens in (False, True):
        d = full(cens)
        for alg in (algorithm, "iter"):
            withheld(risk(fit(d, [2], algorithm=alg, cens=cens), 2), 1)
    d = panel()
    d.loc[d.A == d.W, "Y1"] = 1
    withheld(risk(fit(d, algorithm=algorithm)), 1)
    d.loc[d.A == 1, "Y1"] = 1
    d["Y2"] = np.maximum(d.Y1, d.Y2)
    d["wt"] = np.sort(np.random.default_rng(2).uniform(0.1, 2, len(d)))[::-1]
    for weighted in (True, False):
        r = fit(d, regs={"rule": 1}, algorithm=algorithm, weighted=weighted, outcome=["Y1", "Y2"])
        withheld(risk(r), 1)
        assert len(r.fits["rule @ t=1"].hazard_boundary) == 1
        assert r.fits["rule @ t=1"].hazard.limit_targets == (("rule", None, 1, 1),)
        if not weighted:
            assert risk(r).plugin_std_error == pytest.approx(
                risk(fit(d, regs={"rule": 1}, algorithm="iter")).plugin_std_error
            )


def test_t3_cause():
    """Counting any cause, or ignoring a competing event, changes the limits."""
    d = panel()
    d["B"] = ((d.A == d.W) & (d.index % 5 == 0)).astype(int)

    def limits():
        r = fit(d, outcome={"a": ["Y1"], "b": ["B"]})
        return next(iter(r.fits.values())).hazard.limit_targets

    assert limits() == (("rule", "a", 1, 0),)
    d.loc[(d.A == d.W) & (d.B == 0), "Y1"] = 1
    assert not limits()
    # After early competing events, every remaining follower has cause a.
    d["Y2"] = d.Y1
    d.loc[d.A == d.W, "Y1"] = 0
    d["B2"] = d.B
    r = fit(d, [2], outcome={"a": ["Y1", "Y2"], "b": ["B", "B2"]})
    assert not next(iter(r.fits.values())).hazard.limit_targets


@ALG
def test_t4_prefix(algorithm):
    """A regimen-wide flag or the first decision's mask misclassifies later nodes."""
    d = panel()
    d["Y3"] = np.maximum(d.Y2, d.index % 3 == 0)
    r = fit(d, [1, 2, 3], algorithm=algorithm)
    for t in (1, 2):
        withheld(risk(r, t), 0)
    ordinary = risk(fit(d, [3], algorithm=algorithm), 3)
    assert risk(r, 3).ci == ordinary.ci and ordinary.ci is not None
    d["B"] = np.where(d.Y1 == 1, np.nan, d.index // 2 % 2)
    d.loc[(d.A == d.W) & (d.B == 1), "Y2"] = 1
    rule = DynamicRegimen("rule", (RULE.plan[0], 0), rule_kind="known")
    # Keep the opposite path in the panel. Otherwise the common at-risk mask
    # already removes everyone who deviated at visit two.
    opposite = DynamicRegimen("other", (RULE.plan[0], 1), rule_kind="known")
    joint = fit(d, [2], {"rule": rule, "other": opposite}, algorithm, treatment=["A", "B"])
    withheld(risk(joint, 2), 0)
    assert joint.fits["rule @ t=2"].hazard.limit_targets == (
        ("rule", None, 2, 0),
        ("other", None, 2, 1),
    )


def test_t5_mass():
    """A zero numerator cannot make a policy follower."""
    d = panel()
    for policy in (
        ModifiedPolicy("rule", apply=lambda a, h: np.asarray(h["W"], float), policy_kind="known"),
        Stochastic(lambda h: np.column_stack([1 - h["W"], h["W"]]), "rule", density_kind="known"),
    ):
        withheld(risk(fit(d, regs={"rule": policy})), 0)


def test_t6_weight():
    """Counting zero-weight rows hides the limit and counting units inflates precision."""
    d = panel()
    r = fit(d, cluster=True)
    assert risk(r).plugin_std_error == pytest.approx(
        risk(fit(d, cluster=True, algorithm="iter")).plugin_std_error
    )
    d.loc[0, ["Y1", "wt"]] = [1, 0]
    withheld(risk(fit(d, weighted=True)), 0)
    d.loc[0, "wt"] = 0.001
    assert risk(fit(d, weighted=True)).psi > 0


@ALG
@pytest.mark.parametrize("iso", [False, True])
def test_t7_projection(algorithm, iso):
    """Pooling the bound or restarting from the learner moves an endpoint."""
    d = full()
    kw = {"algorithm": algorithm, "isotonic": iso, "node_bounds": {2: (0, 0.1)}}
    r = fit(d, [1, 2], **kw)
    alone = fit(d, [1], outcome=["Y1", "Y2"], **kw)
    assert risk(r).ci == pytest.approx(risk(alone).ci)
    assert risk(r).psi == pytest.approx(0.8, abs=1e-5)
    assert risk(r, 2).psi == pytest.approx(0.82, abs=1e-5)
    a, b = r.fits.values()
    pair = {"a": replace(a, psi_scaled=0.8), "b": replace(b, psi_scaled=0.55)}
    projected, _ = _project_fits(pair)
    assert projected["a"].influence_curve_scaled is a.influence_curve_scaled
    assert [v.psi_scaled for v in projected.values()] == [0.8, 0.8]
    trio = {"a": pair["a"], "c": replace(a, psi_scaled=0.7, horizon=2), "b": replace(b, horizon=3)}
    trio["b"] = replace(trio["b"], psi_scaled=0.55)
    levels = [v.psi_scaled for v in _project_fits(trio)[0].values()]
    assert levels == pytest.approx([0.75] * 3)
    pair["b"] = replace(pair["b"], hazard_limit_excluded=False)
    assert [v.psi_scaled for v in _project_fits(pair)[0].values()] == [0.675, 0.675]


def test_t7_nodes():
    """Without boundary nodes these fits lose the constant status."""
    for kw in ({"isotonic": True}, {"n_folds": 2, "repeats": 2}):
        withheld(risk(fit(panel(), **kw)), 0, CONSTANT)


@ALG
def test_t8_bounds(algorithm):
    """Only the target's binding bounds through its horizon exclude the limit."""
    d = panel()
    for bounds in ({1: (0, 0.5)}, {2: (0.01, 0.5)}):
        withheld(risk(fit(d, algorithm=algorithm, node_bounds=bounds, outcome=["Y1", "Y2"])), 0)
    for rule in (RULE, 1):
        x = d.copy()
        if rule == 1:
            x.loc[x.A == 1, ["Y1", "Y2"]] = 0
        kw = {"algorithm": algorithm, "node_bounds": {1: (0.002, 0.5), 2: (0.002, 0.5)}}
        r = fit(x, [2], {"rule": rule, "ctl": 0}, **kw)
        withheld(risk(r, 2), 0.003996, BOUND)
        assert risk(r, 2, "ctl").psi == pytest.approx(
            risk(fit(x, [2], {"ctl": 0}, **kw), 2, "ctl").psi
        )
    withheld(risk(fit(full(), [2], algorithm=algorithm, node_bounds={1: (0, 0.5)}), 2), 1)
    assert (
        risk(
            fit(full(True), [2], algorithm=algorithm, cens=True, node_bounds={2: (0, 0.8)}), 2
        ).inference
        == BOUND
    )


@ALG
def test_t12_neighbor(algorithm):
    """Keeping the unsolvable direction changes the control curve."""
    a = risk(fit(panel(), regs={"rule": RULE, "ctl": 0}, algorithm=algorithm), 1, "ctl")
    b = risk(fit(panel(), regs={"ctl": 0}, algorithm=algorithm), 1, "ctl")
    assert a.psi == pytest.approx(b.psi)
    assert a.plugin_std_error == pytest.approx(b.plugin_std_error)
    np.testing.assert_allclose(a.influence_curve, b.influence_curve, atol=1e-7)


def test_t13_near_miss(monkeypatch):
    """A threshold of one event would censor this interval."""
    d = panel()
    d.loc[0, "Y1"] = 1
    assert risk(fit(d)).inference == "constant_node_plugin"
    # One event in each level leaves both checks clear.
    both = d.copy()
    both.loc[201, "Y1"] = 1
    assert risk(fit(both)).ci is not None
    monkeypatch.setattr(LTMLE, "_check_levels", False)
    assert risk(fit(d)).ci is not None


def test_t9_derived():
    """Unflagged inputs let derived targets report false intervals."""
    d = panel()
    d["Y2"] = np.maximum(d.Y2, d.index % 3 == 0)
    regs = {"rule": RULE, "ctl": 0}
    r = fit(d, [1, 2], regs)
    a, b = "risk_regimen[rule @ t=1]", "risk_regimen[ctl @ t=1]"
    with pytest.raises((ValueError, CapabilityError)):
        r.ratio(a, b)
    for fn in (r.rmst, r.rmtl):
        assert fn("rule", 2).inference == ZERO
        assert fn("rule", 2, versus="ctl").inference == ZERO
        assert fn("ctl", 2).ci is not None
    assert r.contrast(lambda x: x[0] - x[1], [a, b]).inference == ZERO
    two = d.copy()
    two.loc[two.A == 1, "Y1"] = 0
    empty = fit(two, regs={"rule": RULE, "all": 1})
    withheld(list(empty.estimates.values())[-1], 0)
    both = fit(d, regs={"rule": RULE, "all": 1, "ctl": 0})
    other = "risk_regimen[all @ t=1]"
    assert both.ratio(other, b).ci is not None
    assert both.contrast(lambda x: x[0] - x[1], [other, b]).ci is not None
    x = fit(d, [1, 2], regs, node_bounds={1: (0.002, 0.5)})
    withheld(x.rmst("rule", 2), 1.998, BOUND)
    d.loc[d.A == d.W, "Y1"] = 1
    assert fit(d, regs=regs).ratio(a, b).inference == ZERO


@pytest.mark.parametrize("folds", [1, 2])
def test_t16_backward(folds):
    """An unmasked step changes the neighbor. Omitting the separate pass leaves the learner."""
    g = np.random.default_rng(0)
    w = g.integers(0, 2, 800)
    a = g.integers(0, 2, 800)
    l = g.random(800) < 0.5
    y1 = g.random(800) < np.where(w == a, 0.0, 0.2)
    u = g.random(800)
    d = pd.DataFrame(
        {
            "W": w,
            "A": a,
            "Y1": y1.astype(float),
            "Y2": (y1 | ((a != w) & (u < 0.2))).astype(float),
            "L": np.where(y1, np.nan, l),
        }
    )
    kw = {
        "algorithm": "one_step",
        "later": True,
        "n_folds": folds,
        "step_size": 0.01,
        "outcome_learner": LogisticRegression(C=1e3),
        "treatment_learner": LogisticRegression(C=1e3),
    }
    withheld(risk(fit(d, [1, 2], **kw), 2), 0, CONSTANT)
    bounds = {1: (0.002, 0.5)}
    r = fit(d, [1, 2], node_bounds=bounds, **kw)
    assert risk(r, 2).inference == CONSTANT
    r = fit(d, [1, 2], node_bounds={**bounds, 2: (0.002, 0.5)}, keep_learners=True, **kw)
    assert risk(r).inference == BOUND
    assert 0.002 <= risk(r).psi < 0.02
    assert r.fits["rule @ t=1"].hazard.limit_targets[0][3].n_iter > 0
    d["Y2"] = np.maximum(d.Y2, (w == a) & (u < 0.15))
    both = fit(d, [1, 2], node_bounds=bounds, **kw)
    assert both.fits["rule @ t=2"].hazard.converged
    assert risk(both, 2).psi == pytest.approx(risk(fit(d, [2], node_bounds=bounds, **kw), 2).psi)
    d.loc[d.W == d.A, "Y2"] = 1
    withheld(risk(fit(d, [2], **kw), 2), 1, CONSTANT)


@pytest.mark.parametrize(
    ("alpha", "zeros", "expected"),
    [(0.10, 2, 39), (0.10, 20, np.inf), (0.05, 1, 40), (0.05, 2, np.inf)],
)
def test_t10_band(alpha, zeros, expected):
    """Dropping zeros changes the rank. Reporting infinity prints an unusable band."""
    from cleverly.inference.bootstrap import (
        BootstrapResult,
        bootstrap_band,
        studentized_critical_value,
    )

    values = np.arange(1.0, 41.0)
    errors = np.ones(40)
    errors[:zeros] = 0
    assert studentized_critical_value(np.array([0]), values[:, None], errors[:, None], alpha) == (
        expected,
        40,
    )
    sample = BootstrapResult({"x": values}, 40, 0, "row", {"x": errors})
    if np.isinf(expected):
        with pytest.warns(UserWarning) as warnings:
            assert bootstrap_band(sample, {"x": 0.0}, {"x": 1.0}, alpha=alpha) is None
        assert "standard error" in str(warnings[0].message)
    else:
        assert bootstrap_band(sample, {"x": 0.0}, {"x": 1.0}, alpha=alpha).bands["x"] == (
            -expected,
            expected,
        )
    values[0] = np.nan
    assert (
        studentized_critical_value(np.array([0]), values[:, None], errors[:, None], alpha)[1] == 39
    )


def test_t10_band_with_too_few_draws():
    """A rank beyond the sample keeps every field of the original band."""
    from dataclasses import asdict

    from cleverly.inference.bootstrap import BootstrapBand, BootstrapResult, bootstrap_band

    sample = BootstrapResult({"x": np.arange(3.0)}, 3, 0, "row", {"x": np.ones(3)})
    band = bootstrap_band(sample, {"x": 0.0}, {"x": 1.0}, alpha=0.05)
    expected = BootstrapBand(np.nan, {"x": (np.nan, np.nan)}, 0.05, 3)
    assert band is not None
    np.testing.assert_equal(asdict(band), asdict(expected))


def test_t10_copy(tmp_path):
    """Losing the flag on replay or dropping a percentile draw changes the result."""
    import cleverly

    d = panel()
    r = fit(d, node_bounds={1: (0.002, 0.5)})
    path = tmp_path / "result"
    r.save(path)
    saved = cleverly.load(path)
    assert saved.fits["rule @ t=1"].hazard_limit_excluded
    assert saved.fits["rule @ t=1"].hazard.limit_targets == (("rule", None, 1, 0),)
    x = fit(d, n_bootstrap=10)
    draws = x.bootstrap.draws["risk_regimen[rule @ t=1]"]
    np.testing.assert_array_equal(draws, np.zeros(10))
    curve = fit(d).diagnostics.truncation_curve(bounds=[0.01, 0.05]).to_frame()
    assert set(curve.lower_bound) == {0.01, 0.05}
    assert (curve.psi == 0).all()


def test_t11_held_and_working_model(monkeypatch):
    """Replacing held cells loses terms. A working model must not filter risks."""
    from cleverly.longitudinal.hazard import HazardInputs
    from tests.unit.test_hazard_msm import LAW, _fit, _msm

    d = panel()
    d["B"] = ((d.A == 0) & (d.Y1 == 0) & (d.index % 3 == 0)).astype(int)
    d.loc[d.A == 1, "Y1"] = 1
    r = fit(d, regs={"all": 1}, outcome={"a": ["Y1"], "b": ["B"]})
    for f in r.fits.values():
        assert f.hazard_boundary[0].terms == 2

    def no_direct_limits(self):
        pytest.fail("working model inspected follower limits")

    monkeypatch.setattr(HazardInputs, "with_limits", no_direct_limits)
    assert not _fit(LAW, _msm()).msm_fits[0].hazard.limit_targets


@ALG
def test_t14_record(algorithm):
    """A missing row or a post-limit initial level misreports the solver."""
    r = fit(panel(), algorithm=algorithm)
    record = r.fits["rule @ t=1"].hazard
    assert record.targets == (("rule", None, 1),)
    assert record.limit_targets == (("rule", None, 1, 0),)
    assert record.converged and record.n_iter == 0
    assert record.score[0] == 0 and record.initial_levels[0] == pytest.approx(0.5)
    rows = r.validate()["score_equations"].report.rows
    assert rows[0].component and rows[0].n_iter == 0
    assert r.assess().validation["score_equations"].report.rows == rows


@pytest.mark.parametrize("algorithm", ["one_step", "iter"])
@pytest.mark.parametrize("arm", [RULE, 1])
def test_t15_empty_node(algorithm, arm):
    """Rows of weight zero cannot keep a full or a censored risk set open."""
    d = panel()
    if arm == 1:
        d["A"] = (d.A == d.W).astype(int)
    followers = d.A == 1 if arm == 1 else d.A == d.W
    d.loc[followers, ["Y1", "Y2"]] = 1
    rows = d.index[followers][:20]
    d.loc[rows, ["Y1", "Y2", "wt"]] = 0
    kw = {"regs": {"rule": arm, "ctl": 0}, "algorithm": algorithm, "weighted": True}
    for x in (d, d[d.wt > 0].reset_index(drop=True)):
        with pytest.raises(LongitudinalError, match="risk set is empty"):
            fit(x, [1, 2], **kw)
        earlier = risk(fit(x, **kw))
        if algorithm == "iter" and (x.wt == 0).any():
            # Constant-target detection in this regression includes zero-weight rows.
            assert earlier.psi == pytest.approx(1)
            with pytest.raises(CapabilityError):
                _ = earlier.ci
        else:
            withheld(earlier, 1)
    d["L"] = np.where(d.Y1, np.nan, d.index % 3)
    for bounds in (None, {2: (0.002, 0.5)}):
        for later in (True, False):
            with pytest.raises(LongitudinalError):
                fit(d, [2], later=later, node_bounds=bounds, **kw)
    d.loc[rows, "wt"] = 0.001
    assert fit(d, [2], **kw).estimates
    d.loc[followers, "wt"] = 0
    with pytest.raises(LongitudinalError):
        fit(d, **kw)
    d.loc[rows[0], "wt"] = 1
    with pytest.raises(LongitudinalError):
        fit(d, n_folds=5, **kw)


def policy(h):
    return np.tile([0.1, 0.9], (len(h), 1))


def only_one(h):
    p = 0.9 * (np.asarray(h["W"]) == 2)
    return np.column_stack([1 - p, p])


@pytest.mark.parametrize("algorithm", ["one_step", "iter", "mean"])
def test_t15_policy(algorithm):
    """Training-only demand, unweighted recipients or unmasked demand give wrong decisions."""
    d = panel()
    d.loc[d.A == 1, "wt"] = 0

    def run(prob, folds):
        return fit(
            d,
            regs={"q": Stochastic(prob, "q", density_kind="known")},
            algorithm=algorithm,
            outcome="Y1" if algorithm == "mean" else ["Y1"],
            weighted=True,
            n_folds=folds,
        )

    for folds in (1, 5):
        with pytest.raises(LongitudinalError):
            run(policy, folds)
    d.loc[1, "W"] = 2
    assert run(only_one, 1).estimates
    d.loc[1, "wt"] = 1
    for prob in (policy, only_one):
        assert run(prob, 1).estimates
        with pytest.raises(LongitudinalError):
            run(prob, 5)
    d.loc[d.A == 1, "wt"] = 0.001
    assert run(policy, 5).estimates


def test_t15_replicate():
    """Using the original weights hides the replicate that loses just one policy level."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.learners import GLM
    from cleverly.longitudinal import LongitudinalData
    from tests.unit.test_replicate_weights_longitudinal import _jk1_frame

    d, design = _jk1_frame()
    d.loc[d.psu != 0, "a1"] = 0
    data = LongitudinalData.from_frame(
        d, replicates=design, outcome="y", treatment="a1", baseline=["w"], weights="wt"
    )
    r = LTMLE(
        {"q": Stochastic(policy, "q", density_kind="known")},
        n_folds=1,
        replicate_variance="refit",
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
        random_state=0,
    ).fit(data)
    record = next(iter(r.estimates.values())).replicate
    assert tuple(record.failed_replicates) == (0,)


@ALG
def test_t1_review(algorithm):
    """The original rule has no follower event although both arms have events."""
    from sklearn.tree import DecisionTreeClassifier

    w = np.repeat([0, 0, 1, 1], 1000)
    a = np.tile([0, 1], 2000)
    y = np.where(a != w, np.random.default_rng(0).random(4000) < 0.2, 0).astype(int)
    d = pd.DataFrame({"W": w, "A": a, "Y1": y})
    kw = {
        "regs": {"rule": RULE, "ctl": 0},
        "outcome_learner": DecisionTreeClassifier(max_depth=3),
        "treatment_learner": LogisticRegression(),
        "n_folds": 2,
    }
    other = fit(d, algorithm="iter", **kw)
    r = fit(d, algorithm=algorithm, **kw)
    withheld(risk(r), 0)
    assert risk(r).plugin_std_error == pytest.approx(risk(other).plugin_std_error)
    assert risk(r).plugin_std_error == pytest.approx(0.0009614, abs=5e-8)
    assert r.fits["rule @ t=1"].hazard.converged
    assert list(r.estimates.values())[-1].inference == list(other.estimates.values())[-1].inference


def test_t5_stochastic():
    """Counting all recipients instead of positive policy mass admits the third arm."""
    i = np.arange(600)
    d = pd.DataFrame({"W": i // 200, "A": i % 3})
    d["Y1"] = ((d.W + 2) % 3 == d.A).astype(int)
    q = Stochastic(
        lambda h: 0.5 * (np.arange(3)[None, :] != (np.asarray(h["W"])[:, None] + 2) % 3),
        "rule",
        density_kind="known",
    )
    for algorithm in ("iterative", "iter"):
        withheld(risk(fit(d, regs={"rule": q}, algorithm=algorithm)), 0)


def test_t8_competition():
    """The competing lower bound excludes one but cannot exclude zero."""
    d = full()
    d["B1"] = ((d.A != d.W) & (d.Y2 == 0) & (d.index % 3 == 0)).astype(int)
    d["B2"] = d.B1
    kw = {"outcome": {"a": ["Y1", "Y2"], "b": ["B1", "B2"]}}
    for j in ("a", "b"):
        bounds = {cause: {1: (0.002 if cause == j else 0.0, 0.5)} for cause in ("a", "b")}
        r = fit(d, [2], node_bounds=bounds, **kw)
        a, b = (r.estimates[f"cif_regimen[rule, {cause} @ t=2]"] for cause in ("a", "b"))
        assert a.psi + b.psi <= 1
        if j == "a":
            withheld(a, 1)
            withheld(b, 0)
        else:
            # At the partial visit the competing hazard stays at its initial .25.
            withheld(a, 0.75, BOUND)
            withheld(b, 0.002, BOUND)


@pytest.mark.usefixtures("exact_grid_law")
def test_t8_continuous():
    """Setting just the assigned dose leaves the observed residual at the wrong hazard."""
    from tests.unit import test_hazard_mtp as grid

    law = grid.GridLaw(n_times=1, censored=False)
    d = law.frame()
    d["Y1"] = (d.A == 0).astype(int)
    r = grid.fit(
        law,
        {"up": grid.policy("continuous", "up")},
        "continuous",
        frame=d,
        targeting="iterative",
        node_bounds={1: (0.002, 0.5)},
    )
    e = risk(r, name="up")
    withheld(e, 0.002, BOUND)
    g = grid.DOSE[d.W.to_numpy(int)]
    a = d.A.to_numpy(int)
    mass = np.select([a == 1, a == 2], [g[:, 0], g[:, 1] + g[:, 2]])
    residual = -0.002 * mass / g[np.arange(len(d)), a]
    np.testing.assert_allclose(e.influence_curve, residual, atol=1e-14)
    assert e.plugin_std_error == pytest.approx(residual.std(ddof=1) / np.sqrt(len(d)))


def test_t11_riesz():
    """Survival remains outside the Riesz estimator."""
    from cleverly.riesz.longitudinal import RieszLTMLE

    with pytest.raises(CapabilityError):
        RieszLTMLE({"ctl": 0}, n_folds=2, random_state=0).fit(
            panel(), outcome=["Y1"], treatment="A", baseline=["W"]
        )


def test_t16_unreceived():
    """A held level alone misses the limit of the rule that assigns both levels."""
    d = panel()
    d.loc[d.W == 1, "A"] = 0
    d["Y1"] = ((d.A == 1) & (d.index % 5 == 0)).astype(int)
    d["Y2"] = np.maximum(d.Y1, (d.A == 1) & (d.index % 7 == 0))
    d["L"] = np.where(d.Y1, np.nan, d.index % 3)
    withheld(risk(fit(d, [2], algorithm="one_step", later=True), 2), 0, CONSTANT)


def test_t9_reports():
    """The curve and its difference keep points, while joint inference refuses the limit."""
    from cleverly.inference.multiplier import simultaneous_bands
    from cleverly.plotting import forest

    d = panel()
    r = fit(d, [1, 2], {"rule": RULE, "ctl": 0})
    assert r.summary()
    frame = r.to_frame()
    assert frame.loc[frame.estimand.str.contains("rule"), "ci_upper"].isna().all()
    assert len(r.plot(scale="survival").axes) >= 2
    assert forest(r).axes
    with pytest.raises(CapabilityError):
        simultaneous_bands(r.estimates)
    name = list(r.estimates)[-1]
    with pytest.raises(CapabilityError):
        r.sensitivity.evalue(name)
    with pytest.raises(CapabilityError):
        r.sensitivity.omitted_confounding(estimand=name)
    d["B1"] = ((d.A == d.W) & (d.index % 5 == 0)).astype(int)
    d["B2"] = d.B1
    competing = fit(
        d, [1, 2], {"rule": RULE, "ctl": 0}, outcome={"a": ["Y1", "Y2"], "b": ["B1", "B2"]}
    )
    assert competing.plot(cause="a").axes


def test_t10_jackknife(monkeypatch):
    """An out-of-range point is finite and the jackknife keeps it under refit_withheld."""
    from cleverly.learners import GLM

    d = panel()
    d["cluster"] = d.index // 20
    d.loc[0, "Y1"] = 1
    current = fit(
        d,
        cluster=True,
        cluster_variance="jackknife",
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
    )
    assert risk(current).inference == "constant_node_plugin"
    assert risk(current).jackknife is None
    monkeypatch.setattr(LTMLE, "_check_levels", False)
    r = fit(
        d,
        cluster=True,
        cluster_variance="jackknife",
        outcome_learner=GLM(family="binomial"),
        treatment_learner=LogisticRegression(C=np.inf, max_iter=1000),
    )
    record = risk(r).jackknife
    assert not record.failed_refits
    assert record.covariance.leave_one_out[0, 0] == 0


@ALG
def test_t8_bound_before_a_free_node(algorithm):
    """The bound of an earlier node still excludes zero, and a full cell there leaves no gap."""
    d = panel()
    kw = {"algorithm": algorithm, "node_bounds": {1: (0.002, 0.5)}}
    withheld(risk(fit(d, [2], **kw), 2), 0.002, BOUND)
    # Nobody the rule treats took treatment, and every treated person has the event at the
    # free visit. The plug-in reads that full cell and must not keep it.
    d.loc[d.W == 1, "A"] = 0
    d["Y1"] = d["Y2"] = (d.A == 1).astype(float)
    d.loc[d.W == 0, "Y1"] = d.loc[d.W == 0, "Y2"] = 0
    d.loc[d.index[d.W == 0][::2], "A"] = 0
    d.loc[d.index[d.W == 0][1::2], ["Y1", "Y2"]] = 1
    kw["node_bounds"] = {2: (0.002, 0.5)}
    withheld(risk(fit(d, [2], **kw), 2), 0.002, BOUND)


@ALG
def test_t8_upper_bound_of_one(algorithm):
    """A lower bound with an upper bound of one still allows a risk of one."""
    d = panel()
    d.loc[d.A == d.W, "Y1"] = 1
    withheld(risk(fit(d, algorithm=algorithm, node_bounds={1: (0.002, 1.0)})), 1)


def test_t1_one_held_level():
    """Followers of one held and one free level form one cell, as in the iterated mean."""
    d = panel()
    d.loc[d.A == 1, "Y1"] = 0
    for cause in (None, "a"):
        outcome = ["Y1"] if cause is None else {"a": ["Y1"], "b": ["B"]}
        d["B"] = ((d.A != d.W) & (d.Y1 == 0) & (d.index % 3 == 0)).astype(int)
        a, b = (fit(d, outcome=outcome, algorithm=alg) for alg in ("iterative", "iter"))
        name = next(iter(a.estimates))
        withheld(a.estimates[name], 0)
        assert a.estimates[name].plugin_std_error == pytest.approx(
            b.estimates[name].plugin_std_error
        )


def test_t16_zero_weight_event():
    """An event of weight zero does not lift the limit of the backward pass."""
    d = panel()
    d["Y2"] = d.Y1
    d["L"] = np.where(d.Y1, np.nan, d.index % 3)
    d.loc[0, ["Y2", "wt"]] = [1, 0]
    r = fit(d, [2], algorithm="one_step", later=True, weighted=True)
    withheld(risk(r, 2), 0, CONSTANT)


def test_limit_warning_names_the_horizon_that_helps():
    """After a full node nobody is at risk, so a later horizon is refused."""
    d = panel()
    with pytest.warns(match="none of its followers had the event. A later horizon"):
        fit(d)
    d.loc[d.A == d.W, "Y1"] = 1
    with pytest.warns(match="had the event at one node. An earlier horizon"):
        fit(d)
