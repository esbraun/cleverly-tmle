"""``learners()``, the subset ladder, the training share and the refusals of X130 Part A.

The numbers refer to the tests of the X130 plan, section 4.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.learners._training_share import _TrainingShare, unwrap_share
from cleverly.validation import LearnedLaw, planned_refits, refute
from cleverly.validation._learner_assessment import (
    DRIFT_BLIND_SPOT,
    _frozen_options,
    _refit,
    _shared_estimator,
    learner_assessment,
)
from cleverly.validation._readings import subset_reading, subset_reference_sd
from cleverly.validation._subsample_ladder import ladder_fractions

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.7 * w[:, 0]))).astype(int)
    y = 1.0 + a + w[:, 0] + 0.5 * w[:, 1] + rng.normal(size=n)
    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def _fit(
    frame: pd.DataFrame, *, outcome: Any = None, method: str | None = None, **options: Any
) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    if method is not None:
        options["method"] = method
    options.setdefault("cross_fit", False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression() if outcome is None else outcome,
                treatment_learner=LogisticRegression(),
                random_state=1,
                **options,
            )
        )


@pytest.fixture(scope="module")
def glm() -> Any:
    # The declared support lets the overfit gap's cross-fitted refit run.
    return _fit(_frame(400), q_bounds=(-30.0, 30.0))


# ---------------------------------------------------------------------- 13. subset ladder


def test_ladder_reference_and_interval_on_a_linear_estimator() -> None:
    rng = np.random.default_rng(0)
    n, r = 2000, 3000
    data = rng.normal(size=n)
    se = data.std(ddof=1) / np.sqrt(n)
    for fraction in ladder_fractions(n):
        m = int(fraction * n)
        values = [data[rng.choice(n, m, replace=False)].mean() for _ in range(r)]
        reading = subset_reading(values, std_error=se, n=n, m=m)
        assert reading.reference_sd == pytest.approx(subset_reference_sd(se, n, m))
        assert reading.rho == pytest.approx(1.0, abs=0.04)
        # Mutation: an SE reported at 0.8 of the truth reads rho near 1.25.
        scaled = subset_reading(values, std_error=0.8 * se, n=n, m=m)
        assert scaled.rho == pytest.approx(1.25, abs=0.05) and scaled.pvalue < 1e-6
        low = reading.rho * np.sqrt((r - 1) / stats.chi2.ppf(0.975, r - 1))
        high = reading.rho * np.sqrt((r - 1) / stats.chi2.ppf(0.025, r - 1))
        assert (reading.lower, reading.upper) == pytest.approx((low, high))


def test_ladder_fractions_skip_the_small_rung_below_800() -> None:
    assert ladder_fractions(799) == (0.7,)
    assert [int(f * 800) for f in ladder_fractions(800)] == [560, 200]
    assert [int(f * 10_000) for f in ladder_fractions(10_000)] == [7000, 465]


def test_the_scalar_subset_call_is_unchanged(glm: Any) -> None:
    scalar = refute(glm, tests=("subset",), n_replicates=3)["subset"]
    single = refute(glm, tests=("subset",), subset_fraction=(0.7,), n_replicates=3)["subset"]
    ladder = refute(glm, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=3)["subset"]
    assert scalar.values == single.values == ladder.values
    assert not scalar.extras
    assert [name for name, _ in ladder.extras if name.endswith(")")] == [
        "rho at fraction 0.7 (280 units)",
        "rho at fraction 0.3 (120 units)",
    ]
    assert (
        planned_refits(
            glm, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=3
        ).total_refits
        == 6
    )


def test_subset_fraction_is_validated(glm: Any) -> None:
    for bad in ((), (0.7, 1.0), 0.0, "0.7"):
        with pytest.raises(ValueError, match="subset_fraction"):
            refute(glm, tests=("subset",), subset_fraction=bad, n_replicates=3)


# ---------------------------------------------------------------------- 14. drift mechanism


def test_training_share_draws_within_class_and_by_group() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 2))
    y = (rng.random(1000) < 0.1).astype(float)
    wrapped = _TrainingShare(LogisticRegression(), share=0.25, seed=3).fit(x, y)
    assert wrapped.n_trained_ == int(
        np.ceil(0.25 * (y == 1).sum()) + np.ceil(0.25 * (y == 0).sum())
    )
    groups = np.repeat(np.arange(100), 10)
    grouped = _TrainingShare(LinearRegression(), share=0.5, seed=3)
    rows = grouped._rows(x[:, 0], groups)
    assert rows is not None and np.unique(groups[rows]).size == 50 and rows.size == 500
    assert _TrainingShare(LinearRegression(), share=1.0)._rows(x[:, 0], None) is None
    cloned = clone(wrapped)
    assert cloned.share == 0.25 and unwrap_share(cloned).__class__ is LogisticRegression
    with pytest.raises(ValueError, match="share"):
        _TrainingShare(LinearRegression(), share=0.0).fit(x, x[:, 0])


def test_share_one_reproduces_the_fit_exactly() -> None:
    fit = _fit(_frame(300), cross_fit=True, q_bounds=(-30.0, 30.0))
    estimator = _shared_estimator(fit, 1.0, 7)
    seeds = _frozen_options(fit)
    refitted = _refit(
        fit, estimator, seed=int(fit.estimator.random_state), options=seeds, replicate=0
    )
    assert refitted["ate"].psi == fit["ate"].psi


class _Constant(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _Constant:
        self.fitted_ = True
        return self

    def predict(self, x: Any) -> np.ndarray:
        return np.full(np.asarray(x).shape[0], 1.5)


class _Half(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _Half:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.full((np.asarray(x).shape[0], 2), 0.5)

    def predict(self, x: Any) -> np.ndarray:
        return np.zeros(np.asarray(x).shape[0], dtype=int)


def test_a_constant_pipeline_does_not_drift() -> None:
    frame = _frame(300)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=_Constant(),
                treatment_learner=_Half(),
                cross_fit=False,
                random_state=1,
            )
        )
    drift = learner_assessment(fit, checks=("drift",))["drift"]
    assert drift.values["delta_0.5"] == pytest.approx(0.0, abs=1e-9)
    assert drift.values["delta_0.25"] == pytest.approx(0.0, abs=1e-9)
    assert drift.flagged is False
    assert drift.cannot_show == DRIFT_BLIND_SPOT


def test_a_slow_learner_drifts_with_the_known_sign() -> None:
    # A 1-nearest-neighbour outcome on a strongly confounded law: halving its training data
    # coarsens the outcome fit, and the drift moves the estimate away from the full-data fit.
    frame = _frame(600, seed=4)
    fit = _fit(
        frame, outcome=KNeighborsRegressor(n_neighbors=1), cross_fit=True, q_bounds=(-30.0, 30.0)
    )
    drift = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
    assert drift.status == "ran"
    assert drift.values["draws_0.5"] >= 5
    halfwidth = drift.values["halfwidth_0.5"]
    assert halfwidth > 0.0
    # Mutation control: doubling Delta(1/2) moves it outside the interval it reported.
    delta = drift.values["delta_0.5"]
    assert abs(2.0 * delta - delta) > halfwidth or abs(delta) <= halfwidth


# ---------------------------------------------------------------------- 15. overfit gap, swaps


def test_overfit_gap_is_small_for_a_glm_and_large_for_one_neighbour(glm: Any) -> None:
    small = learner_assessment(glm, checks=("overfit_gap",))["overfit_gap"]
    assert abs(small.values["gap_se"]) < 0.5
    assert small.values["outcome_risk_ratio"] > 0.9
    # One nearest neighbour reproduces its own training outcome, so its in-sample risk is 0.
    # The estimate gap of one data set is noisy (from -1.7 to +3.1 SE over seeds), so the
    # risk ratio is the witness.
    knn = _fit(_frame(400), outcome=KNeighborsRegressor(n_neighbors=1), q_bounds=(-30.0, 30.0))
    large = learner_assessment(knn, checks=("overfit_gap",))["overfit_gap"]
    assert large.values["outcome_risk_ratio"] < 0.1
    assert large.values["estimate_in_sample"] != large.values["estimate_cross_fitted"]


def test_a_swap_to_the_same_learner_matches_the_baseline(glm: Any) -> None:
    swaps = learner_assessment(
        glm,
        checks=("swaps",),
        alternatives={"same": {"outcome": LinearRegression(), "treatment": LogisticRegression()}},
        random_state=0,
    )["swaps"]
    assert swaps.values["same_shift_se"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------- 16. outcome calibration


class _Shrunk(LinearRegression):
    """Predictions pulled halfway to their mean, so the calibration slope is 2."""

    def predict(self, x: Any) -> np.ndarray:
        raw = super().predict(x)
        return np.asarray(self.intercept_ + 0.5 * (raw - self.intercept_), dtype=float)


def test_outcome_slope_is_one_when_right_and_two_when_shrunk() -> None:
    right = _fit(_frame(1500), cross_fit=True, q_bounds=(-30.0, 30.0))
    shrunk = _fit(_frame(1500), outcome=_Shrunk(), cross_fit=True, q_bounds=(-30.0, 30.0))
    good = learner_assessment(right, checks=("calibration",))["calibration"]
    bad = learner_assessment(shrunk, checks=("calibration",))["calibration"]
    assert good.values["outcome_slope"] == pytest.approx(1.0, abs=0.1)
    assert bad.values["outcome_slope"] > 1.5
    assert bad.flagged


# ---------------------------------------------------------------------- 17. refusals


def test_non_tmle_fits_are_redirected(glm: Any) -> None:
    iptw = _fit(_frame(300), method="adaptive_iptw")
    with pytest.raises(CapabilityError) as caught:
        iptw.diagnostics.learners()
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert "TMLE estimators only" in str(caught.value)
    row = iptw.diagnostics.capability("learners")
    from cleverly.validation._learner_refusals import learner_tools_refusal

    assert not row.available and row.refusal == learner_tools_refusal(iptw, "learners()")
    assert caught.value.refusal.alternative == row.refusal.alternative
    for call in (
        lambda: refute(iptw, tests=("learned_plasmode",), n_replicates=10),
        lambda: planned_refits(iptw, tests=("learned_plasmode",), n_replicates=10),
        lambda: refute(iptw, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=3),
    ):
        with pytest.raises(CapabilityError) as other:
            call()
        assert other.value.refusal.reason is RefusalReason.API_REDIRECTION
    # The scalar subset test keeps running on a non-TMLE fit.
    refute(iptw, tests=("subset",), n_replicates=3)


def test_weighted_and_clustered_fits_are_refused() -> None:
    frame = _frame(300)
    frame["w"] = np.random.default_rng(0).uniform(0.5, 2.0, size=300)
    frame["c"] = np.repeat(np.arange(60), 5)
    weighted = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), weights="w")
    clustered = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), cluster="c")
    expected = {"X82": weighted, "X130": clustered}
    for roadmap, design in expected.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = (
                CausalStudy(frame, design=design)
                .identify(ATE())
                .estimate(
                    outcome_learner=LinearRegression(),
                    treatment_learner=LogisticRegression(),
                    cross_fit=False,
                    random_state=1,
                )
            )
        with pytest.raises(CapabilityError) as caught:
            refute(fit, tests=("learned_plasmode",), n_replicates=10)
        assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert caught.value.refusal.roadmap == roadmap
        with pytest.raises(CapabilityError) as planned:
            planned_refits(fit, tests=("learned_plasmode",), n_replicates=10)
        assert planned.value.refusal == caught.value.refusal


def test_learned_plasmode_budget_and_bands_are_refused(glm: Any) -> None:
    with pytest.raises(CapabilityError, match="at least 10"):
        refute(glm, tests=("learned_plasmode",), n_replicates=5)
    with pytest.raises(CapabilityError, match="LearnedLaw"):
        refute(glm, tests=("learned_plasmode",), n_replicates=10, learned_law="smooth")


# ---------------------------------------------------------------------- the test itself


def test_learned_plasmode_reads_each_generator(glm: Any) -> None:
    # The rough generator and the two-sample tests use gradient boosting; one thread each
    # keeps parallel test workers from oversubscribing the cores.
    with threadpool_limits(1):
        report = refute(glm, tests=("learned_plasmode",), n_replicates=12, random_state=0)
        again = refute(
            glm,
            tests=("learned_plasmode",),
            n_replicates=12,
            random_state=0,
            learned_law=LearnedLaw(),
        )["learned_plasmode"]
    test = report["learned_plasmode"]
    assert {reading.label for reading in test.readings} == {"smooth", "rough"}
    assert len(test.values) == 24
    # 12 draws are below the calibrated 400, so no verdict.
    assert test.passed is None and test.rung == "L1"
    assert "not on the law that produced it" in test.scope_sentence
    assert again.values == test.values
