"""Check treatment routing against direct fits on the rows of each public ATE split."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.learners import SuperLearner
from cleverly.learners._sklearn_logistic import ALPHA_PENALTY

_SEED = 7139
_C = 0.03
_PENALTY = {"alpha": 1.0 / _C} if ALPHA_PENALTY else {"C": _C}


class _RecordingLogistic(LogisticRegression):
    calls = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).calls += 1
        assert sample_weight is not None
        self.received_ = X.copy(), y.copy(), sample_weight.copy()
        return super().fit(X, y, sample_weight=sample_weight)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(_SEED)
    x = rng.normal(size=800)
    p = np.where(x > 0, 0.64, 0.36)
    a = rng.binomial(1, p)
    y = rng.binomial(1, 0.20 + 0.16 * a + 0.27 * (x > 0))
    w = 0.37 + 1.7 * a + 0.76 * (x > 0) + 0.3 * np.tanh(x)
    cluster = np.repeat(np.arange(200), np.tile([2, 6], 100))
    return pd.DataFrame({"x": x, "a": a, "y": y, "w": w, "cluster": cluster, "p0": 1 - p, "p1": p})


def _estimate(
    frame: pd.DataFrame,
    learner: Any,
    *,
    weighted: bool,
    clustered: bool = False,
    tilted: bool = False,
    screen: bool = False,
    jobs: int = 1,
    keep: bool = True,
) -> Any:
    design = PointTreatment(
        outcome="y",
        treatment="a",
        adjustment=("x",),
        weights="w" if weighted else None,
        cluster="cluster" if clustered else None,
        treatment_probabilities={0: "p0", 1: "p1"} if tilted else None,
        mechanism_law="sample" if tilted else None,
    )
    study = CausalStudy(frame.copy(), design=design).identify(ATE())
    return study.estimate(
        outcome_learner=LogisticRegression(),
        treatment_learner=learner,
        screen_treatment=screen,
        min_retain=1,
        n_folds=2,
        repeats=2,
        n_jobs=jobs,
        keep_learners=keep,
        random_state=_SEED,
    )


def _learner(depth: int, *, routing: bool, weight_scaler: bool = False) -> Any:
    model = _RecordingLogistic(**_PENALTY)
    if depth == 0:
        return model
    scale = StandardScaler()
    if routing:
        model.set_fit_request(sample_weight=True)
        scale.set_fit_request(sample_weight=weight_scaler)
    if depth >= 2:
        model = Pipeline([("lr", model)])
    if depth == 3:
        model = Pipeline([("inner", model)])
    return Pipeline([("scale", scale), ("classifier", model)])


def _check_folds(
    frame: pd.DataFrame,
    result: Any,
    *,
    weighted: bool,
    clustered: bool,
    tilted: bool,
    scaled: bool,
    screen: bool,
) -> np.ndarray:
    x = frame[["x"]].to_numpy()
    a = frame.a.to_numpy()
    cluster = frame.cluster.to_numpy()
    sizes = np.bincount(cluster)[cluster]
    raw = frame.w.to_numpy() if weighted else np.ones(len(x))
    w = raw * (len(x) / raw.sum())
    declared = frame[["p0", "p1"]].to_numpy()
    if tilted:
        w = w / declared[np.arange(len(x)), a]
    assignments = np.stack([r.nuisance.folds.assignment for r in result.repeats])
    assert assignments.shape == (2, len(x))
    assert not np.array_equal(assignments[0], assignments[1])
    for repeat in result.repeats:
        nuisance = repeat.nuisance
        fits = nuisance.fitted_learners["propensity"]
        assert len(fits) == nuisance.folds.n_folds == 2
        seen = np.zeros(len(x), dtype=int)
        for train, test in nuisance.folds:
            seen[test] += 1
            if clustered:
                assert not np.intersect1d(cluster[train], cluster[test]).size
            assert np.unique(a[train]).size == 2
            assert abs(x[train].mean() - x.mean()) > 1e-6
            model = fits[nuisance.folds.assignment[test[0]]]
            if screen:
                np.testing.assert_array_equal(model["screen"].get_support(), [True])
                model = model["model"]
            design = x
            if scaled:
                design = StandardScaler().fit(x[train]).transform(x)
                while isinstance(model, Pipeline):
                    model = model.steps[-1][1]
            actual_x, actual_a, actual_w = model.received_
            expected = w[train]
            if tilted:
                expected = expected / expected.mean()
            np.testing.assert_array_equal(actual_x, design[train])
            np.testing.assert_array_equal(actual_a, a[train])
            np.testing.assert_array_equal(actual_w, expected)
            if weighted and not tilted:
                assert not np.array_equal(actual_w, raw[train])
                assert not np.array_equal(actual_w, expected / expected.mean())
            if clustered:
                assert not np.array_equal(actual_w, expected / sizes[train])

            def direct(
                weights: np.ndarray | None,
                design: np.ndarray = design,
                train: np.ndarray = train,
                test: np.ndarray = test,
            ) -> np.ndarray:
                lr = LogisticRegression(**_PENALTY).fit(
                    design[train], a[train], sample_weight=weights
                )
                pred = lr.predict_proba(design[test])
                if tilted:
                    pred *= declared[test]
                    pred /= pred.sum(axis=1, keepdims=True)
                return pred

            oracle = direct(expected)
            np.testing.assert_allclose(
                nuisance.propensity.values[test], oracle, atol=1e-10, rtol=1e-10
            )
            if weighted:
                for wrong in (None, expected[::-1]):
                    assert np.max(np.abs(oracle - direct(wrong))) > 1e-5
            if tilted:
                omitted = raw[train] / raw[train].mean()
                assert np.max(np.abs(oracle - direct(omitted))) > 1e-5
        np.testing.assert_array_equal(seen, np.ones(len(x)))
    return assignments


@pytest.mark.parametrize(
    "weighted,clustered,tilted",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_treatment_pipeline_matches_direct_folds(
    weighted: bool, clustered: bool, tilted: bool
) -> None:
    frame = _frame()
    estimates: dict[bool, float] = {}
    baseline = None
    for routing in (False, True):
        for screen in (False,) if tilted else (False, True):
            for depth in (3,) if tilted else range(4):
                with config_context(enable_metadata_routing=routing):
                    learner = _learner(depth, routing=routing)
                    before = _RecordingLogistic.calls
                    result = _estimate(
                        frame,
                        learner,
                        weighted=weighted,
                        clustered=clustered,
                        tilted=tilted,
                        screen=screen,
                    )
                    assert _RecordingLogistic.calls - before == 4
                    assert not hasattr(learner, "classes_")
                    assignments = _check_folds(
                        frame,
                        result,
                        weighted=weighted,
                        clustered=clustered,
                        tilted=tilted,
                        scaled=depth > 0,
                        screen=screen,
                    )
                    if baseline is None:
                        baseline = assignments
                    np.testing.assert_array_equal(assignments, baseline)
                    reference = estimates.setdefault(depth > 0, result["ate"].psi)
                    assert result["ate"].psi == pytest.approx(reference, abs=1e-10, rel=1e-10)


def _scaled_prediction(
    x: np.ndarray,
    a: np.ndarray,
    w: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    *,
    weighted: bool,
) -> tuple[Any, np.ndarray]:
    scale = StandardScaler().fit(x[train], sample_weight=w[train] if weighted else None)
    model = LogisticRegression(**_PENALTY).fit(
        scale.transform(x[train]), a[train], sample_weight=w[train]
    )
    return scale, model.predict_proba(scale.transform(x[test]))


@pytest.mark.parametrize("backend", ["threading", "loky"])
def test_parallel_candidate_uses_requested_scaler_weights(backend: str) -> None:
    frame = _frame()
    x = frame[["x"]].to_numpy()
    a = frame.a.to_numpy()
    raw = frame.w.to_numpy()
    w = raw * (len(x) / raw.sum())
    baseline = None
    with config_context(enable_metadata_routing=True), parallel_config(backend=backend):
        for jobs, keep in ((1, True), (1, False), (2, False), (2, True)):
            candidate = _learner(3, routing=True, weight_scaler=True)
            ensemble = SuperLearner(
                library=[("nested", candidate)],
                task="classification",
                n_folds=2,
                n_jobs=jobs,
                random_state=_SEED,
            )
            result = _estimate(frame, ensemble, weighted=True, jobs=jobs, keep=keep)
            if baseline is None:
                baseline = result
            assert result["ate"].psi == pytest.approx(baseline["ate"].psi, abs=1e-10, rel=1e-10)
            for repeat, reference in zip(result.repeats, baseline.repeats, strict=True):
                nuisance = repeat.nuisance
                folds = nuisance.folds
                np.testing.assert_array_equal(folds.assignment, reference.nuisance.folds.assignment)
                for train, test in folds:
                    scale, pred = _scaled_prediction(x, a, w, train, test, weighted=True)
                    _, wrong = _scaled_prediction(x, a, w, train, test, weighted=False)
                    assert np.max(np.abs(pred - wrong)) > 1e-5
                    np.testing.assert_allclose(
                        nuisance.propensity.values[test], pred, atol=1e-10, rtol=1e-10
                    )
                    if keep:
                        fitted = nuisance.fitted_learners["propensity"][folds.assignment[test[0]]]
                        assert fitted.learner_names_ == ("nested",)
                        actual = fitted.fitted_learners_[0]["scale"]
                        np.testing.assert_allclose(
                            actual.mean_, scale.mean_, atol=1e-10, rtol=1e-10
                        )
                        np.testing.assert_allclose(actual.var_, scale.var_, atol=1e-10, rtol=1e-10)
                        for inner, valid in fitted.folds_:
                            _, cv = _scaled_prediction(
                                x, a, w, train[inner], train[valid], weighted=True
                            )
                            np.testing.assert_allclose(
                                fitted.cv_predictions_[valid, 0], cv[:, 1], atol=1e-10, rtol=1e-10
                            )
