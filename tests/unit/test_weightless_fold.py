"""Fold support at the fit, on new weights and in bootstrap resamples."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression

from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError
from cleverly.interventions.learned import LearnedRule
from cleverly.learners.crossfit import SplitPlan, random_partition
from tests.unit.test_projection_fold_rank import FOLDS, NEVER, N, frame

LABELS = random_partition(N, 5, seed=0).assignment
RULE = "ey_learned_rule"
SCHEMES = ("pooled", "fold")
AVERAGE = "cv_evaluation=True averages one estimate"


def fit(d: pd.DataFrame, *targets: str, estimator: Any = TMLE, **settings: Any) -> Any:
    options: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": DummyClassifier(),
        "random_state": 0,
        "simultaneous": False,
        "q_bounds": (0.0, 20.0),
        "n_jobs": 1,
    }
    if "split_plan" not in settings:
        options["n_folds"] = 5
    if targets:
        options["estimands"] = targets
    columns = {k: v for k, v in (("weights", "wt"), ("strata", "S"), ("id", "C")) if v in d}
    labels = settings.pop("labels", None)
    method = estimator(**(options | settings))
    if labels is not None:
        from cleverly.learners.crossfit import Folds

        unique, codes = np.unique(labels, return_inverse=True)
        method._frozen_folds = (Folds(codes, len(unique)),)
        method._frozen_seeds = (0,)
    result = method.fit(
        d, outcome="Y", treatment="A", covariates=[k for k in ("V", "W", "S") if k in d], **columns
    )
    return result.single() if hasattr(result, "single") else result


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("planned", [True, False])
def test_required_fold_before_learning(scheme: str, planned: bool) -> None:
    # T1. Only the last of three generated draws lacks a fold value.
    seed = int(np.random.SeedSequence(0).generate_state(3)[2]) % (2**31 - 1)
    split = random_partition(N, 5, seed=0 if planned else seed)
    options: dict[str, Any] = (
        {"split_plan": SplitPlan.from_folds([split])} if planned else {"repeats": 3}
    )
    d = frame([1]).assign(wt=(split.assignment != 0).astype(float))
    where = "validation fold 0" + ("" if planned else " of repeat 2")
    for target in ("ate", "att", "par", "ey_obs", RULE):
        rule = {"learned_rule": LearnedRule()} if target == RULE else {}
        for cv in [True, False] if rule else [True]:
            reason = AVERAGE if cv else "a cross-fitted learned rule reports"
            with pytest.raises(DataError, match=f"^{reason}.*{where} holds no row"):
                fit(
                    d, target, cv_evaluation=cv, targeting_scheme=scheme, **rule, **options, **NEVER
                )


@pytest.mark.parametrize("column", ["S", "C"])
def test_design_refusal_first(column: str) -> None:
    d = frame([1]).assign(wt=1.0)
    d[column] = np.arange(N) % 2 if column == "S" else np.arange(N)
    result = fit(d, "ate", cv_evaluation=True)
    d.loc[next(iter(result.nuisance.folds))[1], "wt"] = 0
    error, reason = (
        (DataError, "with baseline strata")
        if column == "S"
        else (CapabilityError, "at least 2 clusters")
    )
    with pytest.raises(error, match=reason):
        fit(d, "ate", cv_evaluation=True, **NEVER)


def again(result: Any, weights: Any, target: str = "ate") -> Any:
    data = result.data.with_weights(weights, estimated=False)
    return result.estimator.retarget(data, result.nuisance, estimands=(target,))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_retarget(scheme: str) -> None:
    # T2. A stacked replay needs only the weighted row mean.
    d = frame([1]).assign(wt=1.0)
    w = (LABELS != 0).astype(float)
    b = fit(d, "ate", targeting_scheme=scheme, cv_evaluation=True)
    with pytest.raises(DataError, match=AVERAGE):
        again(b, w)
    assert again(b, np.ones(N))[0]["ate"].psi == b.estimates["ate"].psi
    b = fit(d, RULE, learned_rule=LearnedRule(), targeting_scheme=scheme)
    estimates, updates = again(b, w, RULE)
    q = next(iter(updates.values())).targeted
    predictions = np.column_stack([q.arms[level] for level in q.levels])
    rows = (predictions * b.nuisance.regimes.values[:, :, 0]).sum(axis=1)
    value = b.nuisance.scaler.unscale_level(np.average(rows, weights=w))
    name = next(iter(estimates))
    assert estimates[name].psi == pytest.approx(value, abs=1e-12)
    assert estimates[name].psi == pytest.approx(
        again(b, np.maximum(w, 1e-10), RULE)[0][name].psi, abs=1e-9
    )


@pytest.mark.parametrize("case", ["cluster", "stratum", "arm", "cell"])
def test_retarget_design(case: str) -> None:
    s = np.arange(N) % 2
    d = frame([1]).assign(wt=1.0)
    cluster = case == "cluster"
    d["C" if cluster else "S"] = np.arange(N) if cluster else s
    b = fit(d, "ate", cv_evaluation=True)
    ix = next(iter(b.nuisance.folds))[1]
    w = np.ones(N)
    a = d.A.to_numpy()[ix]
    w[ix] = {"cluster": 0, "stratum": s[ix], "arm": a, "cell": np.maximum(a, s[ix])}[case]
    if cluster:
        w[ix[0]] = 1
    with pytest.raises(
        CapabilityError if cluster else DataError,
        match="clusters" if cluster else "baseline strata",
    ):
        again(b, w)
    assert again(b, np.ones(N))[0]["ate"].psi == b.estimates["ate"].psi


@pytest.mark.parametrize("target", ["att", "atc"])
@pytest.mark.parametrize("scheme, cv", [("fold", False), ("pooled", True)])
def test_retarget_arm_shares(target: str, scheme: str, cv: bool) -> None:
    d = frame([1]).assign(wt=1.0)
    b = fit(d, target, targeting_scheme=scheme, cv_evaluation=cv)
    w = np.where((LABELS == 1) & (d.A == 1), 0.0, 1.0)
    with pytest.raises(DataError, match=rf"for {target}, and validation fold 1 gives arm\(s\) \[1"):
        again(b, w, target)
    assert again(b, np.ones(N), target)[0][target].psi == b.estimates[target].psi


@pytest.mark.parametrize("arms", [2, 3])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("target", ["att", "atc"])
def test_arm_shares(arms: int, weighted: bool, target: str) -> None:
    # T4. Every arm, including an arm outside the conditioning event.
    d = frame([1], arms=arms)
    if weighted:
        d["wt"] = 1.0
    for fold, arm in [(0, 0), (1, arms - 1)]:
        mask = (fold == LABELS) & (arm == d.A)
        d.loc[mask, "wt" if weighted else "A"] = 0 if weighted else int(arm == 0)
    reason = "gives arm" if weighted else "holds no row in arm"
    for scheme, cv in [("fold", False), ("pooled", True)]:
        with pytest.raises(
            DataError,
            match=(
                rf"validation fold 0 {reason}\(s\) \[0(?:\.0)?\].*"
                rf"validation fold 1 {reason}\(s\) \[{arms - 1}(?:\.0)?\]"
            ),
        ):
            fit(d, target, targeting_scheme=scheme, cv_evaluation=cv, **NEVER)


def test_rounded_share() -> None:
    d = frame([1])
    d["wt"] = np.where((LABELS == 1) & (d.A == 1), 1e-300, 1.0)
    with pytest.raises(DataError, match=r"gives arm\(s\) \[1(?:\.0)?\] a share .*too small"):
        fit(d, "att", targeting_scheme="fold", **NEVER)


@pytest.mark.filterwarnings("ignore")
def test_random_support() -> None:
    # T7. Count occupied arms directly on each validation set.
    refused = 0
    for seed in range(15):
        rng = np.random.default_rng(seed)
        d = frame(np.arange(40), seed=seed).iloc[:60].copy()
        d["V"] = rng.integers(2, size=60) * 1.0
        d["wt"] = np.where(rng.random(60) < (0.2 if seed % 2 else 0.7), 0, rng.uniform(0.5, 2, 60))
        a, w = d.A.to_numpy(), d.wt.to_numpy()
        counts = [len(set(a[ix[w[ix] > 0]])) for _, ix in random_partition(60, 8, seed=seed)]
        for target in ("ate", "att", "ey_obs", "par"):
            options: dict[str, Any] = {"random_state": seed, "g_bounds": (0.05, 0.95)}
            assert np.isfinite(fit(d, target, cross_fit=False, **options).estimates[target].psi)
            for scheme, cv in itertools.product(SCHEMES, [True, False]):
                options.update(targeting_scheme=scheme, cv_evaluation=cv, n_folds=8)
                reason = None
                if cv and 0 in counts:
                    reason = AVERAGE
                elif target == "att" and (cv or scheme == "fold") and 1 in counts:
                    reason = (
                        "cv_evaluation=True" if cv else 'targeting_scheme="fold"'
                    ) + " reads the arm shares"
                if reason:
                    with pytest.raises(DataError, match="^" + reason):
                        fit(d, target, **options)
                    refused += 1
                else:
                    e = fit(d, target, **options).estimates[target]
                    assert np.isfinite([e.psi, e.variance]).all()
    assert refused == 45


def redraw(count: int) -> np.ndarray:
    return np.array(
        [
            np.random.default_rng(seed).integers(N, size=N)
            for seed in np.random.SeedSequence(0).spawn(count)
        ]
    )


def test_partial_loss() -> None:
    d = frame(np.arange(40)).assign(wt=0.0)
    d.loc[np.random.default_rng(5).choice(N, 26, replace=False), "wt"] = 1.0
    weight = d.wt.to_numpy()[redraw(60)]
    lost = ~weight[:, FOLDS].any(axis=2).all(axis=1)
    with pytest.warns(UserWarning, match="in 2 of them the resample"):
        b = fit(
            d,
            "ate",
            cv_evaluation=True,
            targeting_scheme="fold",
            n_bootstrap=60,
            g_bounds=(0.05, 0.95),
        )
    q = b.bootstrap
    assert q.n_failed == q.n_weightless == lost.sum() == 2
    assert len(q.draws["ate"]) == 58 and np.isfinite(q.draws["ate"]).all()
    assert np.isfinite(q.interval("ate").ci).all()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_total_loss(tmp_path: Any, scheme: str) -> None:
    from cleverly import load
    from tests.unit.test_projection_fold_rank import replicated

    folds = np.array([ix for _, ix in random_partition(N, 10, seed=0)])
    rng = np.random.default_rng(42)
    x = rng.normal(size=N)
    a = rng.integers(2, size=N)
    d = pd.DataFrame({"W": x, "A": a, "Y": 5 + x + a + rng.normal(size=N), "wt": 0.0})
    # Twelve positive rows cover every original fold but no complete resample.
    d.loc[[6, 12, 62, 76, 88, 94, 96, 182, 197, 215, 243, 258], "wt"] = 1.0
    assert not d.wt.to_numpy()[redraw(30)[:, folds]].any(axis=2).all(axis=1).any()
    options: dict[str, Any] = {
        "cv_evaluation": True,
        "n_folds": 10,
        "targeting_scheme": scheme,
        "g_bounds": (0.05, 0.95),
    }
    plain = fit(d, "ey_obs", **options).estimates["ey_obs"]
    with pytest.warns(UserWarning, match="in 30 of them.*No draw is left"):
        b = fit(d, "ey_obs", n_bootstrap=30, **options)
    e = b.estimates["ey_obs"]
    assert (e.psi, e.std_error, e.ci) == (plain.psi, plain.std_error, plain.ci)
    str(b.summary())
    for result in (b, load(b.save(tmp_path / "fit.joblib"))):
        q = result.bootstrap
        assert q.n_weightless == q.n_failed == 30
        assert not q.draws["ey_obs"].size
        assert "30 left a validation fold" in q.withheld_reason
        assert np.isnan(q.interval("ey_obs").ci).all()
        contrast = result.contrast(lambda p: p[0], ["ey_obs"])
        assert contrast.bootstrap.withheld_reason == q.withheld_reason
    with pytest.raises(RuntimeError, match="too unstable"):
        replicated([ValueError("other")] * 3)


def paired_sample() -> tuple[pd.DataFrame, Any]:
    rng = np.random.default_rng(71)
    a = rng.integers(2, size=N)
    x = rng.normal(size=N)
    return pd.DataFrame({"A": a, "W": x, "Y": 5 + x + a + rng.normal(size=N)}), rng


def test_mixed_failures() -> None:
    d, rng = paired_sample()
    ix = [rng.choice(np.flatnonzero(2 * LABELS + d.A.to_numpy() == cell)) for cell in range(10)]
    d["wt"] = 0.0
    d.loc[ix, "wt"] = 1.0
    empty = ~d.wt.to_numpy()[redraw(30)[:, FOLDS]].any(axis=2).all(axis=1)
    assert empty.sum() == 12
    with pytest.warns(UserWarning, match="in 12 of them.*18 failed for other reasons"):
        b = fit(d, "att", cv_evaluation=True, n_bootstrap=30, g_bounds=(0.05, 0.95))
    q = b.bootstrap
    assert (q.n_failed, q.n_weightless) == (30, 12)
    assert "12 left" in q.withheld_reason and "18 failed for other reasons" in q.withheld_reason


@pytest.mark.filterwarnings("ignore:.*omitted from the fold-evaluated report")
def test_rescued_refit() -> None:
    d, _ = paired_sample()
    d["wt"] = (np.arange(N) < 24) * 1.0
    options: dict[str, Any] = {"targeting_scheme": "fold", "g_bounds": (0.05, 0.95)}
    with pytest.warns(UserWarning, match="32 of 60"):
        q = fit(d, "att", "atc", n_bootstrap=60, **options).bootstrap
    assert q.n_weightless == 0
    accepted = []
    for ix in redraw(60):
        sample = d.iloc[ix].reset_index(drop=True)
        w = sample.wt.to_numpy() > 0
        a = sample.A.to_numpy()
        counts = [len(set(a[j[w[j]]])) for j in FOLDS]
        if 1 not in counts:
            assert (0 in counts) == (len(accepted) == 0)
            accepted.append(fit(sample, "att", "atc", **options))
    assert len(accepted) == 28
    for name in ("att", "atc"):
        np.testing.assert_allclose(
            q.draws[name], [r.estimates[name].psi for r in accepted], rtol=1e-12
        )


@pytest.mark.parametrize("target", ["ate", "att", "atc", "par", "msm"])
def test_stacked_oracle(target: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.linear_model import LogisticRegression

    from tests.unit.test_projection_fold_rank import msm

    keep = LABELS != 1
    d = frame(np.arange(40)).assign(wt=np.random.default_rng(3).uniform(0.5, 2, N) * keep)
    options: dict[str, Any] = msm(additive=True) if target == "msm" else {"estimands": (target,)}
    options.update(
        targeting_scheme="fold",
        g_bounds=(0.01, 0.99),
        treatment_learner=LogisticRegression(C=1e6, tol=1e-10, max_iter=1000),
    )
    with pytest.warns(
        UserWarning,
        match=f"'{target}' is omitted.*validation fold 1 holds no row of positive weight.*no usable estimate",
    ):
        whole = fit(d, labels=LABELS, **options)
    # Without the rows of fold 1 the oracle has four folds, which a user's fit refuses (X310).
    monkeypatch.setattr("cleverly.learners.crossfit.MIN_SINGLE_SPLIT_FOLDS", 4)
    kept = fit(d[keep].reset_index(drop=True), labels=LABELS[keep], **options)
    k = int(keep.sum())
    factor = (N / (N - 1)) / (k / (k - 1))
    assert whole.estimates.keys() == kept.estimates.keys()
    for name, e in whole.estimates.items():
        y = kept.estimates[name]
        assert e.psi == pytest.approx(y.psi, abs=1e-7)
        assert e.variance == pytest.approx(
            y.variance * factor, rel=1e-4 if target == "msm" else 1e-7
        )
        if target == "msm":
            assert e.inference == "few_deciding_units_plugin" and not e.supplies_inference
        else:
            assert e.inference == y.inference
    for update in whole.fluctuations.values():
        assert len(update.folds) == 5
        for record in update.folds:
            if LABELS[record.index[0]] == 1:
                assert record.n_iter == 0 and record.converged and not np.any(record.epsilon)
            else:
                assert np.any(record.epsilon)
    report = whole.cv_targeting
    assert not report.fold_evaluated
    report.summary()
    report.to_frame()
    str(whole.summary())


def test_selection_support() -> None:
    from cleverly.estimators import CTMLE

    seed = int(np.random.SeedSequence(0).generate_state(2)[1]) % (2**31 - 1)
    labels = random_partition(N, 5, seed=seed).assignment
    d = frame([1]).assign(wt=(labels != 0).astype(float))
    with pytest.raises(DataError, match="selection fold 0 of repeat 1"):
        fit(d, "ate", estimator=CTMLE, repeats=2, selection_folds=5, **NEVER)
    with pytest.raises(DataError, match="selection fold 0 holds"):
        fit(d, "ate", estimator=CTMLE, selection_split=labels, selection_folds=5, **NEVER)
    outer = d.assign(wt=(LABELS != 0).astype(float))
    b = fit(outer, "ate", estimator=CTMLE, selection_folds=4)
    assert np.isfinite(b.estimates["ate"].psi)
    # The outcome-adaptive mechanism scores no selection fold, so it needs no weight in one.
    oat = fit(outer, "ate", estimator=CTMLE, strategy="oat")
    selection = oat.estimator._selection_partition(oat.data, 0)
    assert any(not oat.data.weights[test].any() for _, test in selection)
    assert np.isfinite(oat.estimates["ate"].psi)
