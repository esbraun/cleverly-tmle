"""``learners()``, the subset ladder, the training share and the refusals of X130 Part A.

The numbers refer to the tests of the X130 plan, section 4.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.learners._training_share import _TrainingShare, unwrap_share
from cleverly.validation import planned_refits, refute
from cleverly.validation._learner_assessment import (
    DRIFT_BLIND_SPOT,
    DRIFT_MAX_DRAWS,
    DRIFT_START_DRAWS,
    DRIFT_TARGET_WIDTH,
    LearnerAssessment,
    LearnerCheck,
    _fit_seed,
    _frozen_options,
    _refit,
    _shared_estimator,
    _value,
    learner_assessment,
)
from cleverly.validation._readings import subset_reading, subset_reference_sd
from cleverly.validation._subsample_ladder import ladder_fractions
from cleverly.validation.nuisance import _critical_value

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
    options.setdefault("random_state", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression() if outcome is None else outcome,
                treatment_learner=LogisticRegression(),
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


def test_a_ladder_gives_no_verdict_and_names_itself() -> None:
    fit = _fit(_frame(300), q_bounds=(-30.0, 30.0))
    ladder = refute(fit, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=20)
    test = ladder.tests[0]
    assert test.passed is None
    assert "ladder" in test.withheld
    # Control: the scalar default on the same point fit gives no verdict for its own reason
    # (X130 plan 2.2), and neither carries the other's evidence.
    scalar = refute(fit, tests=("subset",), n_replicates=20).tests[0]
    assert scalar.passed is None
    assert scalar.withheld and "ladder" not in scalar.withheld
    # The ladder prints its own false-positive rate, which a reader acts on.
    assert "12% to 50%" in test.evidence and "12% to 50%" not in scalar.evidence
    assert scalar.scope_sentence != test.scope_sentence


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


def test_a_drtmle_share_refit_repeats_the_fit_at_the_fit_seed() -> None:
    # DRTMLE seeds its secondary regressions from the estimator's random_state, which the
    # frozen folds and learner seeds do not cover. The drift refits at the fit's own seed, so a
    # full share reproduces the fit; the nonzero witness is the same refit at another seed.
    with threadpool_limits(1):
        fit = _fit(
            _frame(300),
            outcome=RandomForestRegressor(n_estimators=5, min_samples_leaf=10, n_jobs=1),
            method="drtmle",
            cross_fit=True,
            n_folds=3,
            q_bounds=(-30.0, 30.0),
        )
        options = _frozen_options(fit)
        estimator = _shared_estimator(fit, 1.0, 12345)
        repeated = _refit(fit, estimator, seed=_fit_seed(fit), options=options, replicate=0)
        other = _refit(fit, estimator, seed=12345, options=options, replicate=0)
    assert _fit_seed(fit) == 1
    assert repeated["ate"].psi == fit["ate"].psi
    assert other["ate"].psi != fit["ate"].psi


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
    # The constant learner stands for plan test 14's "consistent for a wrong function" case: it
    # converges at once to a function other than the truth, so its Delta is near 0 and the
    # report prints the blind-spot sentence.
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
    assert drift.flagged is None
    assert drift.cannot_show == DRIFT_BLIND_SPOT


def test_an_unseeded_fit_drifts_from_a_full_share_reference() -> None:
    # An unseeded fit cannot be repeated, so one full-share refit at the shared seed is the
    # reference; it counts as a refit and the check says why.
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    checks = {}
    for seed in (None, 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = (
                CausalStudy(_frame(300), design=design)
                .identify(ATE())
                .estimate(
                    outcome_learner=_Constant(),
                    treatment_learner=_Half(),
                    cross_fit=True,
                    q_bounds=(-30.0, 30.0),
                    random_state=seed,
                )
            )
        assert (_fit_seed(fit) is None) == (seed is None)
        checks[seed] = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
        planned = learner_assessment(fit, checks=("drift",), plan_only=True)["drift"]
        # An unseeded fit adds one full-share reference refit to the plan too.
        assert planned.refits == 2 * DRIFT_MAX_DRAWS + (seed is None)
        assert ("plus 1 reference refit" in planned.reading) == (seed is None)
    drift, seeded = checks[None], checks[1]
    assert drift.values["delta_0.5"] == pytest.approx(0.0, abs=1e-9)
    assert drift.refits == seeded.refits + 1
    assert any("was not seeded" in line for line in drift.detail)
    assert not any("was not seeded" in line for line in seeded.detail)


class _Shrinking(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """An arm contrast of ``c / (scale m)`` that shrinks with the ``m`` rows it trains on.

    Its prediction reads no row of the data, only how many there are, so a share refit and a
    full refit at ``scale = share`` give the same prediction and the drift has a closed form.
    """

    def __init__(self, c: float = 20.0, scale: float = 1.0) -> None:
        self.c = c
        self.scale = scale

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _Shrinking:
        x = np.asarray(x, dtype=float)
        binary = [j for j in range(x.shape[1]) if set(np.unique(x[:, j])) <= {0.0, 1.0}]
        self.arm_ = binary[0]
        self.offset_ = self.c / (self.scale * len(x))
        return self

    def predict(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return 0.5 + self.offset_ * x[:, self.arm_]


class _ShrinkingLogit(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """``expit(0.7 W1 + d / (scale m))``: the law's propensity with an error shrinking in ``m``."""

    def __init__(self, d: float = 60.0, scale: float = 1.0) -> None:
        self.d = d
        self.scale = scale

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _ShrinkingLogit:
        self.classes_ = np.array([0, 1])
        self.offset_ = self.d / (self.scale * len(np.asarray(x)))
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(0.7 * np.asarray(x, dtype=float)[:, 0] + self.offset_)))
        return np.column_stack([1.0 - p, p])

    def predict(self, x: Any) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] > 0.5).astype(int)


def _shrinking_fit(scale: float) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(_frame(400), design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=_Shrinking(scale=scale),
                treatment_learner=_ShrinkingLogit(scale=scale),
                random_state=1,
                cross_fit=True,
                q_bounds=(-30.0, 30.0),
            )
        )


def test_a_slow_pipeline_drifts_by_its_closed_form() -> None:
    # Both nuisances' errors shrink with the training rows, so the remainder vanishes with n,
    # and the drift at share f equals a full refit with the errors of f m rows. The share draw
    # rounds f m, so the two agree to about 1%; the draws do not vary.
    fit = _shrinking_fit(1.0)
    se = fit["ate"].plugin_std_error
    expected = {
        share: (_shrinking_fit(share)["ate"].psi - fit["ate"].psi) / se for share in (0.5, 0.25)
    }
    drift = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
    for share, value in expected.items():
        assert abs(value) > 0.5  # the nonzero witness
        assert drift.values[f"delta_{share:g}"] == pytest.approx(value, rel=0.01)
    assert drift.values["halfwidth_0.5"] == pytest.approx(0.0, abs=1e-9)
    assert drift.flagged is None
    assert "lagged" not in drift.reading


def test_the_implied_rate_needs_both_drifts_to_differ_from_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The slow pipeline's share draws do not vary, so both intervals have width 0 and exclude
    # the nonzero drifts: the rate is read. Widths set by hand then put one drift at a time
    # inside its interval, and the rate line goes.
    import cleverly.validation._learner_assessment as module

    fit = _shrinking_fit(1.0)
    plain = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
    half, quarter = abs(plain.values["delta_0.5"]), abs(plain.values["delta_0.25"])
    assert quarter > 1.5 * half > 0
    assert plain.values["halfwidth_0.5"] < 1e-9 and "implied_rate_b" in plain.values
    original = module._interval
    cut = (half + quarter) / 2

    def widths(wide_above: bool) -> Any:
        def interval(draws: Any, reference: float) -> tuple[float, float, float]:
            delta, _, sd = original(draws, reference)
            wide = (abs(delta) > cut) == wide_above
            return delta, (10.0 * abs(delta) if wide else 0.05), sd

        return interval

    for wide_above in (True, False):  # Delta(1/4) inside, then Delta(1/2) inside
        monkeypatch.setattr(module, "_interval", widths(wide_above))
        drift = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
        assert "implied_rate_b" not in drift.values
        assert not any("rate b" in line for line in drift.detail)


def test_drift_states_its_blind_spot_when_it_gives_no_reading(
    glm: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Drift cannot see a learner that converges to the wrong function. The two tests of a run
    # check read the statement there; these are the paths that end without a reading.
    from cleverly.validation import _learner_families as families

    module = importlib.import_module("cleverly.validation._learner_assessment")

    def drift(fit: Any, **options: Any) -> LearnerCheck:
        return learner_assessment(fit, checks=("drift",), random_state=0, **options)["drift"]

    def failing(*_args: Any, seed: int, replicate: int, **_kwargs: Any) -> Any:
        return module.ReplicationFailure(
            replicate=replicate, seed=seed, error_type="ValueError", message="no refit"
        )

    checks = {"planned": drift(glm, plan_only=True)}
    with monkeypatch.context() as patch:
        patch.setattr(module, "_refit", failing)
        checks["failed shares"] = drift(glm)
        checks["failed reference"] = drift(_fit(_frame(300), random_state=None))
    with monkeypatch.context() as patch:
        patch.setattr(families, "design_thinning", lambda data: object())
        patch.setattr(
            families, "design_preflight", lambda design, shares: dict.fromkeys(shares, "none kept")
        )
        checks["refused"] = drift(glm)
    assert {name: check.status for name, check in checks.items()} == {
        "planned": "planned",
        "failed shares": "failed",
        "failed reference": "failed",
        "refused": "refused",
    }
    assert checks["failed reference"].refits == 1 < checks["failed shares"].refits
    for name, check in checks.items():
        assert check.cannot_show == DRIFT_BLIND_SPOT, name
    assert "converges to the wrong function" in DRIFT_BLIND_SPOT


def test_drift_stops_at_the_declared_width() -> None:
    # A well-specified linear pipeline: the share draws scatter, and the stopping rule ends
    # them once the Delta(1/2) interval is at most DRIFT_TARGET_WIDTH wide, before the cap.
    fit = _fit(_frame(400), cross_fit=True, q_bounds=(-30.0, 30.0))
    drift = learner_assessment(fit, checks=("drift",), random_state=0)["drift"]
    assert drift.values["halfwidth_0.5"] <= DRIFT_TARGET_WIDTH
    assert DRIFT_START_DRAWS < drift.values["draws_0.5"] < DRIFT_MAX_DRAWS
    assert drift.flagged is None
    assert drift.cannot_show == DRIFT_BLIND_SPOT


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


def test_the_overfit_gap_reads_the_skip_form_and_draws_nothing(
    glm: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gap reads only slope metrics, so both of its nuisance readings take the skip form
    (``weight_reading=False``): no inverse-weight redraw on the fit or on its refit."""
    from cleverly.validation import _weight_calibration as iw

    draws: list[int] = []
    shipped = iw._member_draws
    monkeypatch.setattr(
        iw, "_member_draws", lambda lay, b, rng: draws.append(b) or shipped(lay, b, rng)
    )
    check = learner_assessment(glm, checks=("overfit_gap",))["overfit_gap"]
    assert check.values, check
    assert draws == []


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


class _Mirrored(LinearRegression):
    """Predictions mirrored around their mean, so the calibration slope is -1."""

    def predict(self, x: Any) -> np.ndarray:
        raw = super().predict(x)
        return np.asarray(2.0 * raw.mean() - raw, dtype=float)


def test_an_outcome_slope_below_zero_is_a_finding() -> None:
    mirrored = _fit(_frame(1500), outcome=_Mirrored(), cross_fit=True, q_bounds=(-30.0, 30.0))
    check = learner_assessment(mirrored, checks=("calibration",))["calibration"]
    assert check.values["outcome_slope"] < -0.5
    assert check.flagged
    assert "move against what they predict" in check.reading


def test_calibration_sums_over_clusters_and_widens_with_the_family() -> None:
    # A cluster-level covariate and cluster-level noise make the slope's score, residual
    # times centred prediction, move together within a cluster; the slope's standard error
    # must be the cluster sandwich, which is wider than the row sandwich here.
    rng = np.random.default_rng(4)
    cluster = np.repeat(np.arange(120), 10)
    w1 = rng.normal(size=120)[cluster]
    w2 = rng.normal(size=1200)
    a = (rng.random(1200) < 1.0 / (1.0 + np.exp(-0.7 * w1))).astype(int)
    noise = rng.normal(scale=1.5, size=120)[cluster] * w1 + rng.normal(size=1200)
    y = 1.0 + a + w1 + 0.5 * w2 + noise
    frame = pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Y": y, "c": cluster})
    designs = {
        "rows": PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
        "clusters": PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2"), cluster="c"
        ),
    }
    checks = {}
    for label, design in designs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = (
                CausalStudy(frame, design=design)
                .identify(ATE())
                .estimate(
                    outcome_learner=LinearRegression(),
                    treatment_learner=LogisticRegression(),
                    cross_fit=True,
                    q_bounds=(-30.0, 30.0),
                    random_state=1,
                )
            )
        checks[label] = learner_assessment(fit, checks=("calibration",))["calibration"]
    rows, clusters = checks["rows"].values, checks["clusters"].values
    # The clustered fit folds by cluster, so the slopes differ a little; ten rows sharing
    # their score make the cluster sandwich well over the row one.
    assert clusters["outcome_slope_se"] > 1.5 * rows["outcome_slope_se"]
    # The interval is the slope plus or minus the Bonferroni value for the tested family,
    # which counts the two slopes and the two arms' inverse-weight members (X132): 120
    # clusters clear the 40-cluster floor, so both members are in the family.
    tested = [key[: -len("_slope")] for key in clusters if key.endswith("_slope")]
    members = [key[: -len("_iw_wald")] for key in clusters if key.endswith("_iw_wald")]
    assert len(tested) == 2 and members == ["propensity[0]", "propensity[1]"]
    family = len(tested) + len(members)
    assert checks["clusters"].reading.startswith(f"{family} tested model(s)")
    for name in tested:
        slope, se = clusters[f"{name}_slope"], clusters[f"{name}_slope_se"]
        half = stats.norm.ppf(1.0 - 0.05 / (2 * family)) * se
        assert f"interval {slope - half:.3f} to {slope + half:.3f}" in checks["clusters"].reading
        # Mutation control: the slopes' count alone gives a narrower interval, not printed.
        narrow = stats.norm.ppf(1.0 - 0.05 / (2 * len(tested))) * se
        assert f"interval {slope - narrow:.3f} " not in checks["clusters"].reading
    for name in members:
        assert f"{name} inverse weights: Wald" in checks["clusters"].reading
        # A clustered fit keeps the chi-square reference: no redraws.
        assert np.isnan(clusters[f"{name}_iw_draws"])
        assert "by the chi-square reference" in checks["clusters"].reading
    assert _critical_value(2) > _critical_value(1) == pytest.approx(stats.norm.ppf(0.975))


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
    with pytest.raises(CapabilityError) as other:
        refute(iptw, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=3)
    assert other.value.refusal.reason is RefusalReason.API_REDIRECTION
    # The scalar subset test keeps running on a non-TMLE fit.
    refute(iptw, tests=("subset",), n_replicates=3)


def test_a_refused_subsample_check_reads_refused_and_runs_nothing(
    glm: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A refusal the ladder meets before its first refit must read as refused, plan nothing and
    # run nothing, and the assessment row must name the check as not read.
    from cleverly._refusal import Refusal
    from cleverly.assessment import AssessmentStatus, _learners_item

    refute_module = importlib.import_module("cleverly.validation.refute")
    refusal = Refusal(RefusalReason.INVALID_DECLARATION, "an injected refusal")

    def no_refit(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a refused check ran refute")

    monkeypatch.setattr(refute_module, "refute_refusal", lambda *_a, **_k: refusal)
    monkeypatch.setattr(refute_module, "refute", no_refit)
    for plan_only in (False, True):
        check = learner_assessment(glm, checks=("subsample",), plan_only=plan_only)["subsample"]
        assert check.status == "refused"
        assert check.reading == f"Refused before any refit: {refusal.message()}"
        assert check.refits == 0
    item = _learners_item(learner_assessment(glm, checks=("subsample",)), glm)
    assert item.status is AssessmentStatus.WARNING
    assert "not read: subsample refused" in item.detail


@pytest.mark.parametrize("kind", ["continuous_survival"])
def test_refute_redirects_the_ladder_of_a_part_d_family(kind: str) -> None:
    # X130 Part D reads the ladder of these families in learners(), which keeps each unit's
    # fold label; refute's tuple subset_fraction redirects there before any refit. Part C's
    # longitudinal fits run it (tests/unit/test_learner_assessment_longitudinal.py, T10).
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS[kind].build()
    estimand = next(iter(fit.estimates))
    with pytest.raises(CapabilityError) as caught:
        refute(
            fit, estimand=estimand, tests=("subset",), subset_fraction=(0.7, 0.3), n_replicates=3
        )
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert "diagnostics.learners(checks=('subsample',))" in str(caught.value)
    # The scalar subset test is not refused for an X130 reason. The sweep's
    # small survival fit may still refuse it for a data reason (an arm loses a cause's events
    # in a subsample), which is not this row's refusal.
    try:
        refute(fit, estimand=estimand, tests=("subset",), n_replicates=3)
    except CapabilityError as scalar:
        assert kind == "continuous_survival"
        assert scalar.refusal.roadmap != "X130"


def _replicate_fit(route: str) -> Any:
    """A point TMLE fit with JK1 replicate weights over 16 PSUs, read by ``route``.

    Sixteen PSUs give the 15 degrees of freedom the refit route needs in sample.
    """
    from cleverly import ReplicateDesign
    from cleverly.data import CausalData
    from cleverly.estimators import TMLE
    from cleverly.learners import GLM

    psus, per = 16, 12
    rng = np.random.default_rng(5)
    psu = np.repeat(np.arange(psus), per)
    w1 = rng.normal(size=psu.size) + rng.normal(size=psus)[psu]
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * w1)))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.2 + 0.6 * a + 0.5 * w1))))
    wt = rng.uniform(1.0, 3.0, psu.size)
    frame = pd.DataFrame({"y": y, "a": a, "w1": w1, "wt": wt})
    for g in range(psus):
        frame[f"jk{g}"] = wt * np.where(psu == g, 0.0, psus / (psus - 1))
    data = CausalData.from_frame(
        frame,
        outcome="y",
        treatment="a",
        covariates=["w1"],
        weights="wt",
        replicates=ReplicateDesign(columns=tuple(f"jk{g}" for g in range(psus)), type="JK1"),
    )
    estimator = TMLE(
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        cross_fit=False,
        random_state=0,
        replicate_variance=route,
        estimands=["ate"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data).single()


@pytest.fixture(scope="module", params=["linearized", "refit"])
def replicate_fit(request: pytest.FixtureRequest) -> Any:
    return _replicate_fit(request.param)


def test_a_replicate_weight_fit_runs_the_learner_tools_on_whole_psus(
    replicate_fit: Any,
) -> None:
    # X130 Part D: the share refits thin whole PSUs, the replicate columns of a kept PSU still
    # describe it, and a refit-route fit's refits read the linearized variance. The ladder
    # refuses as a check status (R-D9), and refute redirects nothing: it refuses with R-D9 too.
    from cleverly.validation import _learner_families as families
    from cleverly.validation._learner_refusals import learner_tools_refusal

    assert replicate_fit.data.replicates is not None
    assert learner_tools_refusal(replicate_fit, "learners()") is None
    assert replicate_fit.diagnostics.capability("learners").available
    report = replicate_fit.diagnostics.learners(checks=("calibration", "subsample"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    assert by["subsample"].status == "refused"
    assert by["subsample"].reading == families.REPLICATE_LADDER_REFUSAL
    request = {"estimand": "ate", "tests": ("subset",), "subset_fraction": (0.7, 0.3)}
    for call in (refute, planned_refits):
        with pytest.raises(CapabilityError) as other:
            call(replicate_fit, n_replicates=3, **request)
        assert other.value.refusal.roadmap == "X130"
    design = families.design_thinning(replicate_fit.data)
    assert design is not None and design.kind == "replicate"
    # Sixteen PSUs of twelve rows: the design unit is the PSU, not the row.
    assert int(design.groups.max()) + 1 == 16


def test_a_replicate_weight_fit_plans_its_refits_on_the_linearized_route(
    replicate_fit: Any,
) -> None:
    from cleverly.validation._learner_assessment import _base_estimator

    planned = learner_assessment(replicate_fit, checks=("drift", "swaps"), plan_only=True)
    assert planned.planned_refits > 0
    # A refit-route fit would refit every replicate column inside each refit.
    assert _base_estimator(replicate_fit).replicate_variance == "linearized"


def test_learners_run_on_a_blip_projection() -> None:
    # X130 Part D reaches the blip family: the row is available and calibration reads every
    # node fit (tests/unit/test_learner_assessment_families.py covers the checks).
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["blip_projection"].build()
    row = fit.diagnostics.capability("learners")
    assert row.available
    report = fit.diagnostics.learners(checks=("calibration",))
    assert report.checks[0].name == "calibration"


def test_the_plot_draws_the_drift_ladder() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    drift_values = {"delta_0.5": 0.4, "delta_0.25": 0.9, "halfwidth_0.5": 0.1}
    drift_values["halfwidth_0.25"] = 0.2
    drift = LearnerCheck("drift", "ran", "", "", "", "", values=drift_values)
    figure = LearnerAssessment("ate", 1.0, 0.1, (drift,), 0, False).plot()
    (ax,) = figure.axes
    assert ax.get_title() == "Training-size drift"
    assert list(ax.lines[0].get_ydata()) == [0.0, 0.4, 0.9]
    plt.close(figure)
    empty = LearnerAssessment("ate", 1.0, 0.1, (), 0, False).plot()
    assert not empty.axes[0].axison
    plt.close(empty)


def test_a_ctmle_share_refit_shrinks_its_declared_candidates() -> None:
    from cleverly import CollaborativeTMLEMethod, CrossFitting, ModelSpec
    from cleverly.validation._learner_assessment import _ctmle_share_sentence

    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    models = ModelSpec(outcome_learner=LinearRegression(), treatment_learner=LogisticRegression())

    def ctmle(**settings: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                CausalStudy(_frame(300), design=design)
                .identify(ATE())
                .estimate(
                    method=CollaborativeTMLEMethod(
                        models=models, cross_fitting=CrossFitting(enabled=False), **settings
                    )
                )
            )

    fit = ctmle(
        strategy="learners",
        treatment_candidates=(LogisticRegression(C=0.01), LogisticRegression()),
    )
    shared = _shared_estimator(fit, 0.5, 3)
    assert all(isinstance(entry, _TrainingShare) for entry in shared.treatment_candidates)
    assert all(entry.share == 0.5 for entry in shared.treatment_candidates)
    assert "not shrunk" not in _ctmle_share_sentence(fit.estimator)
    assert "lasso path" in _ctmle_share_sentence(ctmle(strategy="lasso").estimator)
    assert "derivative strategy" in _ctmle_share_sentence(ctmle(strategy="derivative").estimator)
    # Precomputed propensities cannot be refit, so every check that refits is refused.
    p = 1.0 / (1.0 + np.exp(-0.7 * _frame(300)["W1"].to_numpy()))
    arrays = ctmle(
        strategy="derivative",
        treatment_candidates=(
            np.column_stack([1 - p, p]),
            np.column_stack([0.95 - 0.8 * p, 0.05 + 0.8 * p]),
        ),
    )
    report = learner_assessment(arrays, checks=("drift", "swaps", "calibration"), random_state=0)
    assert report["drift"].status == "refused" and report["swaps"].status == "refused"
    assert "precomputed propensity" in report["drift"].reading
    assert report["calibration"].status == "ran"


def test_an_overfit_gap_the_estimator_refuses_reads_refused() -> None:
    # An in-sample continuous fit without q_bounds: the cross-fitted refit is refused by the
    # estimator on this data, which is known before any refit.
    fit = _fit(_frame(300))
    check = learner_assessment(fit, checks=("overfit_gap",))["overfit_gap"]
    assert check.status == "refused"
    assert check.reading.startswith("Refused before any refit:")
    assert "q_bounds" in check.reading
    assert check.refits == 0
    # The plan states the same refusal instead of counting a refit that will not run.
    planned = learner_assessment(fit, checks=("overfit_gap",), plan_only=True)["overfit_gap"]
    assert planned.status == "refused" and planned.refits == 0
    cross = learner_assessment(
        _fit(_frame(300), q_bounds=(-30.0, 30.0)), checks=("overfit_gap",), plan_only=True
    )["overfit_gap"]
    assert cross.status == "planned" and cross.refits == 1


def test_the_subsample_check_prints_each_rung_and_no_verdict() -> None:
    fit = _fit(_frame(900), q_bounds=(-30.0, 30.0))
    check = learner_assessment(fit, checks=("subsample",), random_state=0)["subsample"]
    assert check.status == "ran" and check.flagged is None
    assert check.reading.startswith("No verdict")
    assert "rho at fraction 0.7 (630 units)" in check.reading
    # 200 of 900 units is more than a tenth, so the small rung makes no claim about the regime.
    assert "rho at fraction 0.223 (200 units) (small step):" in check.reading
    assert "nearer b/n -> 0" not in check.reading
    assert "95% interval" in check.reading and ", p = " in check.reading
    assert "too few units" not in check.reading


def test_the_small_rung_is_labelled_nearer_b_over_n_only_below_the_share(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The label follows refute's own share rule, so moving the share moves both together.

    monkeypatch.setattr(
        importlib.import_module("cleverly.validation.refute"), "_SMALL_RUNG_SHARE", 0.3
    )
    fit = _fit(_frame(900), q_bounds=(-30.0, 30.0))
    check = learner_assessment(fit, checks=("subsample",), random_state=0)["subsample"]
    assert "(200 units) (small step, nearer b/n -> 0):" in check.reading
    assert "is nearer the b/n -> 0 regime" in check.reading


def test_an_unset_seed_inherits_the_fit_and_is_recorded() -> None:
    # A seeded fit repeats its readings without a seed; an unseeded fit records the seed it
    # drew, and passing that seed back repeats them.
    seeded = _fit(_frame(300), cross_fit=True, q_bounds=(-30.0, 30.0))
    first = learner_assessment(seeded, checks=("drift",))
    second = learner_assessment(seeded, checks=("drift",))
    assert first.random_state == second.random_state == _fit_seed(seeded)
    assert first["drift"].values == second["drift"].values
    unseeded = _fit(_frame(300), cross_fit=True, q_bounds=(-30.0, 30.0), random_state=None)
    drawn = learner_assessment(unseeded, checks=("drift",))
    assert drawn.random_state is not None
    again = learner_assessment(unseeded, checks=("drift",), random_state=drawn.random_state)
    assert again["drift"].values == drawn["drift"].values


def test_the_subsample_check_says_when_the_data_are_too_small_for_a_small_rung() -> None:
    fit = _fit(_frame(500), q_bounds=(-30.0, 30.0))
    check = learner_assessment(fit, checks=("subsample",), random_state=0)["subsample"]
    assert "rho at fraction 0.7 (350 units)" in check.reading
    assert "small step, nearer" not in check.reading
    assert "too few units for a small step" in check.reading


def test_the_overfit_gap_of_a_repeated_fit_refits_once_in_sample() -> None:
    fit = _fit(_frame(400), cross_fit=True, repeats=2, q_bounds=(-30.0, 30.0))
    check = learner_assessment(fit, checks=("overfit_gap",))["overfit_gap"]
    assert check.status == "ran", check.reading
    assert abs(check.values["gap_se"]) < 1.0


def test_ratio_readings_use_the_log_scale_of_their_standard_error() -> None:
    # A risk ratio's SE is on the log scale, so a shift in SE units must read log estimates;
    # the natural-scale shift is about psi times larger.
    from cleverly import RiskRatio

    rng = np.random.default_rng(6)
    frame = _frame(600, seed=6)
    risk = 1.0 / (1.0 + np.exp(-(-1.0 + 1.2 * frame["A"] + 0.6 * frame["W1"])))
    frame["Y"] = (rng.random(600) < risk).astype(float)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            CausalStudy(frame, design=design)
            .identify(RiskRatio())
            .estimate(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                random_state=1,
            )
        )
    alias = next(iter(fit.estimates))
    estimate = fit[alias]
    assert estimate.psi > 1.5
    check = learner_assessment(fit, checks=("overfit_gap",), estimand=alias)["overfit_gap"]
    assert check.status == "ran", check.reading
    in_sample = check.values["estimate_in_sample"]
    cross_fitted = check.values["estimate_cross_fitted"]
    se = estimate.plugin_std_error
    expected = (np.log(in_sample) - np.log(cross_fitted)) / se
    assert check.values["gap_se"] == pytest.approx(expected, rel=1e-9)
    assert _report_is_log(fit, alias)
    # The drift and the swaps read each refit through _value, on the same log scale.
    assert _value(fit, alias) == pytest.approx((np.log(estimate.psi), se))
    # Mutation control: the natural-scale gap differs by about the ratio itself.
    natural = (in_sample - cross_fitted) / se
    assert abs(natural - expected) > 0.2 * abs(expected)


def test_the_implied_rate_needs_a_ratio_above_two() -> None:
    from cleverly.validation._learner_assessment import implied_rate

    rate, sentence = implied_rate(3.0)
    assert rate == pytest.approx(1.0) and "rate b of about 1.00" in sentence
    assert implied_rate(1.5)[0] is None
    assert "no rate is implied" in implied_rate(2.0)[1]


def _report_is_log(fit: Any, alias: str) -> bool:
    report = learner_assessment(fit, checks=("calibration",), estimand=alias)
    return report.log_scale and "Standard error (log scale)" in str(report.summary())


def test_a_band_reading_has_three_places() -> None:
    # The band rule fails any interval not wholly inside its band, which a valid pipeline's often
    # is, so the report separates a crossing interval from one wholly outside (plan review 13, M2).
    from types import SimpleNamespace

    from cleverly.validation.refute import _band_place, _band_sentence

    def reading(lower: float, upper: float) -> SimpleNamespace:
        band = (-0.2, 0.2)
        return SimpleNamespace(
            lower=lower, upper=upper, band=band, inside=band[0] <= lower and upper <= band[1]
        )

    sentence = "the bias lies inside its equivalence band"
    inside, crossing, outside = reading(-0.1, 0.1), reading(-0.003, 0.202), reading(0.36, 0.56)
    assert [_band_place(item) for item in (inside, crossing, outside)] == [
        "inside",
        "not shown inside",
        "outside",
    ]
    assert _band_sentence(sentence, inside) == sentence
    # Neither of the other two may keep the claim of a reading that lies inside.
    assert "not shown inside" in _band_sentence(sentence, crossing)
    assert "lies outside" in _band_sentence(sentence, outside)
    below = reading(-0.56, -0.36)
    assert _band_place(below) == "outside"


def test_a_fit_that_reports_no_estimate_is_refused_with_a_reason() -> None:
    """A result that holds no estimate is refused with a reason, not an IndexError.

    A one-policy contrast used to return such a result; it is now refused when it is built
    (X156-F1), so the guard is reached here by emptying a fitted result's estimates.
    """
    import dataclasses

    from cleverly import ModifiedTreatmentPolicyEffect
    from cleverly.interventions import Shift

    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"W": rng.standard_normal(200)})
    frame["A"] = 0.5 * frame["W"] + rng.standard_normal(200)
    frame["Y"] = frame["A"] + frame["W"] + rng.standard_normal(200)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), treatment_kind="continuous"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = study.estimate(
            ModifiedTreatmentPolicyEffect([Shift(0.0, cap=None), Shift(0.5, cap=None)]),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            ratio="density",
            q_bounds=(-20.0, 20.0),
            random_state=3,
        )
    assert fitted.estimates
    result = dataclasses.replace(fitted, estimates={})
    with pytest.raises(ValueError, match="the fit reports no estimate"):
        result.diagnostics.learners(checks=("calibration",))


def test_a_rung_s_interval_off_1_names_its_direction() -> None:
    # Review B3 (S3): a rung below 1 is not the short-SE direction, and the reading says so.
    from types import SimpleNamespace

    from cleverly.validation import _learner_assessment as la

    def reading(lower: float, upper: float) -> str:
        key = "rho at fraction 0.7 (700 units)"
        extras = {key: (lower + upper) / 2, key + ", 95% lower": lower, key + ", 95% upper": upper}
        test = SimpleNamespace(
            passed=None,
            withheld="a subsample ladder is a reading and gives no verdict",
            rung="L1",
            detail="detail",
            name="subset",
            extras=extras,
            scope_sentence="It cannot indicate bias.",
        )
        return la._opt_in_reading(test)

    assert la._RHO_BELOW in reading(0.80, 0.95)
    assert la._RHO_ABOVE not in reading(0.80, 0.95)
    assert la._RHO_ABOVE in reading(1.05, 1.30)
    assert la._RHO_BELOW not in reading(1.05, 1.30)
    straddles = reading(0.90, 1.10)
    assert la._RHO_ABOVE not in straddles and la._RHO_BELOW not in straddles
