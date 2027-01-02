"""A zero fitted column is a fact about the raw predictions, independent of target."""

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import DataError, PositivityWarning
from cleverly.learners import SuperLearner

_PREFIX = "The fitted probability of arm "


def _sample():
    rng = np.random.default_rng([419170936, 84, 62, 5])
    return pd.DataFrame(
        {
            "X": rng.normal(size=500),
            "A": rng.binomial(1, 0.2, 500),
            "Y": rng.binomial(1, 0.5, 500).astype(float),
        }
    )


def _majority():
    return DummyClassifier(strategy="most_frequent")


def _fit(frame, targets, learner, *, design=None, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = (
            TMLE(
                estimands=targets,
                outcome_learner=DummyClassifier(),
                treatment_learner=learner,
                random_state=419170936,
                n_folds=5,
                **options,
            )
            .fit(
                frame,
                treatment="A",
                outcome="Y",
                covariates=["X", "S"] if "S" in frame else ["X"],
                **(design or {}),
            )
            .single()
        )
    hits = [
        str(w.message)
        for w in seen
        if w.category is PositivityWarning and _PREFIX in str(w.message)
    ]
    stored = [r for r in result.fit_warnings if _PREFIX in r.message]
    assert [(r.category, r.message, r.count) for r in stored] == [
        ("PositivityWarning", m, 1) for m in hits
    ]
    return result, hits


@pytest.mark.parametrize("targets", [("att",), ("atc",), ("ate",), ("att", "atc", "ate"), ("ey0",)])
@pytest.mark.parametrize("flip", [False, True])
def test_either_arm_including_unused(targets, flip):
    frame = _sample()
    if flip:
        frame.A = 1 - frame.A
    _, (message,) = _fit(frame, targets, _majority())
    assert f"arm {int(not flip)} is zero on all 500 " in message


class _StratumZero(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X):
        x, s = np.asarray(X).T
        p = np.where(s > 0.5, 0, 1 / (1 + np.exp(-0.5 * x)))
        return np.column_stack([1 - p, p])


def test_small_stratum_below_general_warning():
    rng = np.random.default_rng(3)
    x = rng.normal(size=600)
    s = (rng.random(600) < 0.04) * 1
    frame = pd.DataFrame(
        {
            "X": x,
            "S": s,
            "A": rng.binomial(1, 1 / (1 + np.exp(1.2 - 0.5 * x))),
            "Y": rng.binomial(1, 1 / (1 + np.exp(-x))) * 1.0,
        }
    )
    result, (message,) = _fit(
        frame, ("att",), _StratumZero(), cross_fit=False, design={"strata": ["S"]}
    )
    assert "arm 1 is zero on all 20 positive-weight rows, stratum S=1" in message
    assert sum(r.category == "PositivityWarning" for r in result.fit_warnings) == 1


def test_all_cells_collapse_and_sweep_does_not_reissue():
    frame = _sample()
    result, (message,) = _fit(frame, ("att",), _majority(), repeats=3, targeting_scheme="fold")
    assert message.count(_PREFIX) == 1 and "500 positive-weight rows." in message
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        saved = loads(dumps(result))
        assert saved.fit_warnings == result.fit_warnings
        saved.summary()
        saved.contrast(lambda v: 2 * v[0], ["att"])
        assert len(saved.diagnostics.truncation_curve()) == 7
    assert not any(_PREFIX in str(w.message) for w in seen)


def test_super_learner():
    _, (message,) = _fit(
        _sample(),
        ("att", "atc"),
        SuperLearner([("a", _majority()), ("b", _majority())]),
        cross_fit=False,
    )
    assert "arm 1 is zero" in message


class _Folds(list):
    is_single = False


def _cells():
    rows = np.arange(6)
    data = SimpleNamespace(
        n=6,
        weights=np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
        two_phase=None,
        strata=np.array([0, 0, 0, 0, 1, 1]),
        n_strata=2,
        arm_label=str,
        stratum_label=str,
    )
    folds = _Folds([(rows[3:], rows[:3]), (rows[:3], rows[3:])])

    def draw(p):
        return SimpleNamespace(
            folds=folds,
            fits_treatment=True,
            treatment_mechanism="estimated",
            riesz=None,
            propensity=SimpleNamespace(arms=(0, 1), values=np.column_stack([1 - p, p])),
        )

    return data, [draw(np.full(6, 0.5)), draw(np.array([0, 0, 0.7, 0.5, 0.5, 0.5]))]


def _scan(data, draws, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        TMLE(**options)._warn_on_zero_arm_probability(data, draws)
    return [str(w.message) for w in seen if w.category is PositivityWarning]


@pytest.mark.parametrize("options", [{"targeting_scheme": "fold"}, {"cv_evaluation": True}])
def test_only_second_repeat_first_fold(options):
    data, draws = _cells()
    (message,) = _scan(data, draws, **options)
    assert message.count(_PREFIX) == 1
    assert "arm 1 is zero on all 2 positive-weight rows, repeat 2, fold 1, stratum 0." in message
    assert not _scan(data, draws)


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_confounding_law(reverse):
    rows = []
    for x, treated in enumerate((10, 30)):
        for a, n in enumerate((100 - treated, treated)):
            q = 0.5 if a else (0.8 if bool(x) != reverse else 0.2)
            rows.extend((x, a, float(j < round(q * n))) for j in range(n))
    frame = pd.DataFrame(rows, columns=["X", "A", "Y"])
    result, (message,) = _fit(frame, ("att",), _majority(), cross_fit=False, outcome_by_arm=True)
    assert "200 positive-weight" in message
    sign = -1 if reverse else 1
    assert result["att"].psi == pytest.approx(sign * 0.0375)
    means = frame[frame.A == 0].groupby("X").Y.mean()
    assert 0.5 - frame[frame.A == 1].X.map(means).mean() == pytest.approx(-sign * 0.15)


def test_controls_and_unchanged_inference(monkeypatch):
    frame = _sample()
    targets = ("att", "atc", "ate")
    for learner in (DummyClassifier(), LogisticRegression()):
        assert not _fit(frame, targets, learner)[1]
    active, hits = _fit(frame, targets, _majority())
    assert len(hits) == 1
    monkeypatch.setattr(TMLE, "_warn_on_zero_arm_probability", lambda *args: None)
    muted, none = _fit(frame, targets, _majority())
    assert not none
    assert active.covariance().tobytes() == muted.covariance().tobytes()
    for name in targets:
        a, b = active[name], muted[name]
        assert (a.psi, a.ci, a.inference) == (b.psi, b.ci, b.inference)
        assert a.influence_curve.tobytes() == b.influence_curve.tobytes()


def test_skips():
    data, draws = _cells()
    draw = draws[1]
    draw.propensity.values[:] = [1, 0]
    assert _scan(data, [draw])
    for key, value in (
        ("fits_treatment", False),
        ("treatment_mechanism", "known"),
        ("riesz", object()),
    ):
        assert not _scan(data, [SimpleNamespace(**(vars(draw) | {key: value}))])
    from cleverly.interventions import Incremental

    assert not _scan(data, [draw], incremental=[Incremental(2.0)])


def test_phase_mask_underflow_and_empty_cells():
    data, draws = _cells()
    draw = draws[1]
    data.weights[:] = [1, 1, 1, 0, 0, 0]
    data.two_phase = SimpleNamespace(phase_two=np.array([True, True, False, True, True, True]))
    (message,) = _scan(data, [draw])
    assert message.count(_PREFIX) == 1 and "2 positive-weight rows." in message
    data.weights[0] = 1e-40
    draw.propensity.values[0, 1] = 1e-300
    assert not _scan(data, [draw])


def test_labelled_mixed_hits_in_column_order():
    data, draws = _cells()
    data.arm_label = ("blue", "green", "red").__getitem__
    for draw in draws:
        draw.propensity.arms = (2, 0, 1)
        draw.propensity.values = np.tile([0.0, 0.0, 1.0], (6, 1))
    draws[0].propensity.values[4] = [0.0, 0.5, 0.5]
    (message,) = _scan(data, draws)
    assert message.count(_PREFIX) == 4
    assert "arm red is zero on all 5 positive-weight rows." in message
    assert "arm green" not in message
    assert (
        message.index("arm red")
        < message.index("repeat 1, stratum 0")
        < message.index("repeat 2, stratum 0")
        < message.index("repeat 2, stratum 1")
    )


def test_weighted_clusters_and_refusal():
    x = np.arange(500)
    frame = pd.DataFrame(
        {
            "X": x,
            "A": x % 5 == 0,
            "Y": (x % 3 == 0) * 1.0,
            "W": (x % 11 != 0) * 1.0,
            "C": x // 5,
            "S": x % 2,
        }
    )

    def run(df):
        return _fit(
            df,
            ("att", "ate"),
            _majority(),
            cross_fit=False,
            outcome_by_arm=True,
            design={"weights": "W", "id": "C", "strata": ["S"]},
        )

    result, (message,) = run(frame)
    assert "454 positive-weight rows." in message
    assert result["att"].psi == pytest.approx(0.000916, abs=1e-6)
    assert run(frame.assign(W=100 * frame.W).iloc[::-1])[1] == [message]
    with pytest.raises(DataError):
        run(frame.assign(Y=0.0))


def test_only_reported_sampling_pass():
    from sklearn.linear_model import LinearRegression

    from tests.unit._two_phase_support import cohort

    frame = cohort(1200, 419170937)
    with warnings.catch_warnings(record=True):
        result = (
            TMLE(
                estimands=("ate",),
                outcome_learner=DummyClassifier(),
                treatment_learner=_majority(),
                sampling_learner=LogisticRegression(),
                phase_one_learner=LinearRegression(),
                cross_fit=False,
                random_state=419170936,
            )
            .fit(
                frame,
                treatment="A",
                outcome="Y",
                covariates=["W1", "W2"],
                phase_two="C",
                phase_one=["W1", "Y"],
            )
            .single()
        )
    (record,) = [r for r in result.fit_warnings if _PREFIX in r.message]
    assert record.count == 1 and f"all {int(frame.C.sum())} positive-weight" in record.message


def test_unconverged():
    result, (message,) = _fit(
        _sample(), ("ate",), _majority(), max_iter=1, step_bound=1e-8, step_search=False
    )
    assert "arm 1" in message and not result.fluctuations["mean"].converged


@pytest.mark.parametrize("reference", ["a", "c"])
def test_three_labels_and_reference(reference):
    frame = _sample()
    frame.A = np.where(frame.A == 1, "b", np.where(frame.index % 10 == 1, "c", "a"))
    _, (message,) = _fit(frame, ("ate",), _majority(), reference=reference)
    assert message.count(_PREFIX) == 2
    assert message.index("arm b") < message.index("arm c")


def test_missing_outcome_and_rescaling():
    from sklearn.dummy import DummyRegressor

    frame = _sample()
    frame["R"] = (frame.index % 7 != 0) * 1.0
    frame.loc[frame.R == 0, "Y"] = np.nan
    for scale in (1.0, 100.0):
        with warnings.catch_warnings(record=True):
            fit = (
                TMLE(
                    outcome_learner=DummyRegressor(),
                    cross_fit=False,
                    treatment_learner=_majority(),
                    missingness_learner=LogisticRegression(),
                    random_state=419170936,
                    estimands=("ate",),
                )
                .fit(
                    frame.assign(Y=scale * (frame.Y + 0.01 * frame.X)),
                    treatment="A",
                    outcome="Y",
                    covariates=["X"],
                    delta="R",
                )
                .single()
            )
        (record,) = [r for r in fit.fit_warnings if _PREFIX in r.message]
        assert "500 positive-weight rows." in record.message


def test_absent_observed_arm():
    with pytest.raises(DataError):
        _fit(_sample().assign(A=0), ("ate",), _majority())
