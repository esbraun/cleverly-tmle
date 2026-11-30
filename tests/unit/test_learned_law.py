"""The learned law of X130 Part A: truth, variance, noise, smoothing, knobs and realism.

The numbers refer to the tests of the X130 plan, section 4.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from threadpoolctl import threadpool_limits

from cleverly import ATE, ATT, CausalStudy, CounterfactualMean, PointTreatment, RiskRatio
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.validation import CoverageStudy, Generator, LearnedLaw, planned_refits
from cleverly.validation._learned_law import (
    SMOOTHED_REFUSED_KINDS,
    _covariate_sampler,
    _Pool,
    _two_sample,
    ideal_pass_rate,
)
from cleverly.validation._readings import EquivalenceBands, band_readings

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _expit(values: Any) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.asarray(values, dtype=float))))


def _frame(n: int, *, seed: int = 0, binary: bool = False, cells: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1]})
    if cells:
        frame["B"] = rng.integers(0, 2, size=n).astype(float)
    a = (rng.random(n) < _expit(0.8 * w[:, 0])).astype(int)
    frame["A"] = a
    if binary:
        frame["Y"] = (rng.random(n) < _expit(-0.3 + 0.7 * a + w[:, 1])).astype(float)
    else:
        frame["Y"] = 1.0 + a * (1.0 + w[:, 0]) + w[:, 1] + rng.normal(scale=0.5 + 0.5 * a, size=n)
    return frame


def _fit(frame: pd.DataFrame, estimand: Any = None, **options: Any) -> Any:
    adjustment = tuple(column for column in frame.columns if column not in ("A", "Y"))
    design = PointTreatment(outcome="Y", treatment="A", adjustment=adjustment)
    binary = set(np.unique(frame["Y"])) <= {0.0, 1.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE() if estimand is None else estimand)
            .estimate(
                outcome_learner=LogisticRegression() if binary else LinearRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                random_state=1,
                **options,
            )
        )


def _linear(a: float, w: np.ndarray) -> np.ndarray:
    """A known outcome mean with a heterogeneous effect: 1 + a (1 + W1) + W2."""
    return 1.0 + a * (1.0 + w[:, 0]) + w[:, 1]


def _known(**options: Any) -> LearnedLaw:
    generator = Generator("known", outcome=_linear, treatment=LogisticRegression())
    return LearnedLaw(generators=(generator,), **options)


@pytest.fixture(scope="module")
def continuous() -> Any:
    return _fit(_frame(300))


@pytest.fixture(scope="module")
def binary() -> Any:
    return _fit(_frame(300, binary=True))


# ---------------------------------------------------------------------- 1. empirical truth


def test_empirical_truth_is_the_finite_sum(continuous: Any) -> None:
    frozen = _known(covariates="empirical").fit(continuous)
    w = np.asarray(continuous.data.covariates, dtype=float)
    effect = _linear(1.0, w) - _linear(0.0, w)
    truth = frozen.truth("ate")
    assert truth.variance == 0.0 and truth.points == 300
    assert truth.value == pytest.approx(float(effect.mean()), abs=1e-12)


def test_empirical_att_and_risk_ratio_are_finite_sums(binary: Any) -> None:
    att = _fit(_frame(300), ATT())
    frozen = _known(covariates="empirical").fit(att)
    w = np.asarray(att.data.covariates, dtype=float)
    g = frozen.probabilities(w, np.arange(w.shape[0]))[:, 1]
    effect = _linear(1.0, w) - _linear(0.0, w)
    assert frozen.truth("att").value == pytest.approx(float(g @ effect / g.sum()), abs=1e-12)

    ratio = _fit(_frame(300, binary=True), RiskRatio())
    frozen = LearnedLaw(generators=(Generator("weak", kind="weak"),), covariates="empirical").fit(
        ratio
    )
    w = np.asarray(ratio.data.covariates, dtype=float)
    expected = frozen.mean(1.0, w).mean() / frozen.mean(0.0, w).mean()
    truth = frozen.truth("rr")
    assert truth.log_scale
    assert truth.value == pytest.approx(float(expected), abs=1e-12)


def test_empirical_stratum_truths_are_the_finite_sums() -> None:
    # A stratified ATE's truth sums the known effect over the stratum's own rows only.
    frame = _frame(300)
    frame["V"] = (frame["W1"] > 0).astype(float)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "V"), strata=("V",))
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
    frozen = _known(covariates="empirical").fit(fit)
    w = frame[["W1", "W2", "V"]].to_numpy(dtype=float)
    effect = 1.0 + w[:, 0]
    strata = [alias for alias in fit.estimates if "V=" in alias]
    assert len(strata) == 2
    for alias in strata:
        level = float(alias.split("V=")[1].rstrip("]"))
        members = w[:, 2] == level
        assert frozen.truth(alias).value == pytest.approx(effect[members].mean(), abs=1e-12)
    # Mutation control: the two strata differ, so a pooled sum would fail one of them.
    assert abs(effect[w[:, 2] == 0].mean() - effect[w[:, 2] == 1].mean()) > 1.0


# ---------------------------------------------------------------------- 2. smoothed truth


def _brute(frozen: Any, points: int, seed: int) -> tuple[float, float]:
    """A brute-force ATT on fresh smoothed points: its value and Monte Carlo SE."""
    rng = np.random.default_rng(seed)
    rows, w = frozen.sampler.draw(rng, points)
    g = frozen.probabilities(w, rows)[:, 1]
    effect = _linear(1.0, w) - _linear(0.0, w)
    value = float(g @ effect / g.sum())
    contribution = g * (effect - value) / g.mean()
    return value, float(contribution.std() / np.sqrt(points))


def test_smoothed_ate_matches_the_cell_mean_closed_form(continuous: Any) -> None:
    frozen = _known(bandwidth=1.0).fit(continuous)
    truth = frozen.truth("ate")
    w = np.asarray(continuous.data.covariates, dtype=float)
    # The smoothing keeps the mean of W1, so the effect 1 + W1 averages to 1 + mean(W1), up to
    # the reflection into range at the tails.
    closed = 1.0 + float(w[:, 0].mean())
    assert truth.variance > 0.0
    assert abs(truth.value - closed) <= 4.0 * np.sqrt(truth.variance) + 2e-3


def test_smoothed_att_is_evaluated_at_the_new_point(continuous: Any) -> None:
    att = _fit(_frame(300), ATT())
    frozen = _known(bandwidth=1.5).fit(att)
    truth = frozen.truth("att", variance_target=1e-6)
    brute, brute_se = _brute(frozen, 400_000, seed=11)
    tolerance = 4.0 * np.sqrt(truth.variance + brute_se**2)
    assert abs(truth.value - brute) <= tolerance
    # Mutation: weight by g at the source row instead of at W~. Its shift must be visible.
    rng = np.random.default_rng(12)
    rows, w = frozen.sampler.draw(rng, 400_000)
    source = np.asarray(att.data.covariates, dtype=float)[rows]
    g_source = frozen.probabilities(source, rows)[:, 1]
    effect = _linear(1.0, w) - _linear(0.0, w)
    mutated = float(g_source @ effect / g_source.sum())
    assert abs(mutated - brute) > 3.0 * tolerance


def test_smoothed_risk_ratio_reads_on_the_log_scale() -> None:
    ratio = _fit(_frame(300, binary=True), RiskRatio())
    frozen = LearnedLaw(generators=(Generator("weak", kind="weak"),), bandwidth=1.0).fit(ratio)
    truth = frozen.truth("rr", variance_target=1e-6)
    rng = np.random.default_rng(5)
    _, w = frozen.sampler.draw(rng, 400_000)
    m1, m0 = frozen.mean(1.0, w), frozen.mean(0.0, w)
    log_brute = float(np.log(m1.mean() / m0.mean()))
    contribution = (m1 - m1.mean()) / m1.mean() - (m0 - m0.mean()) / m0.mean()
    brute_var = float(contribution.var() / w.shape[0])
    assert truth.log_scale
    assert abs(truth.reading_value - log_brute) <= 4.0 * np.sqrt(truth.variance + brute_var)


def _fourth(a: float, w: np.ndarray) -> np.ndarray:
    """A mean whose effect, a W1^4, reads a moment that smoothing changes."""
    return 1.0 + a * w[:, 0] ** 4 + w[:, 1]


def test_smoothed_ate_is_not_a_source_row_lookup() -> None:
    # Smoothing keeps each cell's mean and covariance, so a linear or quadratic effect cannot
    # tell W~ from its source row. On uniform covariates the fourth moment moves (1.8 for the
    # uniform against about 2.7 at h = 1), so the effect a W1^4 can.
    rng = np.random.default_rng(3)
    frame = _frame(300)
    frame["W1"] = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=300)
    fit = _fit(frame)
    law = LearnedLaw(
        generators=(Generator("fourth", outcome=_fourth, treatment=LogisticRegression()),),
        bandwidth=1.0,
    )
    frozen = law.fit(fit)
    truth = frozen.truth("ate", variance_target=1e-6)
    rows, w = frozen.sampler.draw(np.random.default_rng(31), 400_000)
    brute = float((w[:, 0] ** 4).mean())
    brute_se = float((w[:, 0] ** 4).std() / np.sqrt(w.shape[0]))
    tolerance = 4.0 * np.sqrt(truth.variance + brute_se**2)
    assert abs(truth.value - brute) <= tolerance
    # Mutation: the effect read at the source row.
    source = np.asarray(fit.data.covariates, dtype=float)[rows]
    assert abs(float((source[:, 0] ** 4).mean()) - brute) > 3.0 * tolerance


def _uniform_fit(estimand: Any) -> Any:
    rng = np.random.default_rng(3)
    frame = _frame(300)
    frame["W1"] = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=300)
    return _fit(frame, estimand)


def test_smoothed_rule_truth_reads_the_rule_at_the_new_point() -> None:
    # A static rule of a continuous covariate, d(W) = 1(W1 > 0), is rebuilt on each drawn
    # point: E[m(d(W~), W~)]. Reading the rule at the source row instead mixes arms at points
    # whose W1 crossed zero under the smoothing.
    from cleverly import RegimeMean
    from cleverly.interventions import Rule

    rule = Rule(lambda f: (f["W1"] > 0).astype(int), "pos", rule_kind="known")
    fit = _fit(_frame(300), RegimeMean((rule,)))
    alias = next(iter(fit.estimates))
    frozen = _known(bandwidth=1.5).fit(fit)
    truth = frozen.truth(alias, variance_target=1e-6)
    rows, w = frozen.sampler.draw(np.random.default_rng(37), 400_000)
    chosen = (w[:, 0] > 0).astype(float)
    values = _linear(1.0, w) * chosen + _linear(0.0, w) * (1.0 - chosen)
    brute, brute_se = float(values.mean()), float(values.std() / np.sqrt(values.size))
    tolerance = 4.0 * np.sqrt(truth.variance + brute_se**2)
    assert abs(truth.value - brute) <= tolerance
    # Mutation: the rule read at the source row.
    source = (np.asarray(fit.data.covariates, dtype=float)[rows][:, 0] > 0).astype(float)
    lookup = float((_linear(1.0, w) * source + _linear(0.0, w) * (1.0 - source)).mean())
    assert abs(lookup - brute) > 3.0 * tolerance


def test_smoothed_msm_truth_is_the_projection_on_the_new_points() -> None:
    # A linear MSM in the arm projects the arm means onto (1, a): its slope is E[m(1, W~)] -
    # E[m(0, W~)] = E[W1~^4], which smoothing moves away from the source rows' value.
    from cleverly import MSMProjection
    from cleverly.msm import MSM

    fit = _uniform_fit(MSMProjection(MSM.linear()))
    frozen = LearnedLaw(
        generators=(Generator("fourth", outcome=_fourth, treatment=LogisticRegression()),),
        bandwidth=1.0,
    ).fit(fit)
    slope_alias = list(fit.estimates)[1]
    truth = frozen.truth(slope_alias, variance_target=1e-6)
    rows, w = frozen.sampler.draw(np.random.default_rng(41), 400_000)
    effect = w[:, 0] ** 4
    brute, brute_se = float(effect.mean()), float(effect.std() / np.sqrt(effect.size))
    tolerance = 4.0 * np.sqrt(truth.variance + brute_se**2)
    assert abs(truth.value - brute) <= tolerance
    source = np.asarray(fit.data.covariates, dtype=float)[rows]
    assert abs(float((source[:, 0] ** 4).mean()) - brute) > 3.0 * tolerance


def _cubic(a: float, w: np.ndarray) -> np.ndarray:
    """A mean whose effect, a W1^3, a projection on a W1 reads through the third moment."""
    return 1.0 + a * w[:, 0] ** 3 + w[:, 1]


def test_smoothed_msm_projects_on_the_modifier_at_the_new_point() -> None:
    # With a modifier the MSM design (1, a, W1, a W1) is rebuilt at each drawn point. The
    # a:W1 coefficient is the projection of W1~^3 on W1~, which reads the fourth moment of the
    # smoothed law; evaluating the design at the source row instead moves it by about 0.6.
    from cleverly import MSMProjection
    from cleverly.msm import MSM

    fit = _uniform_fit(MSMProjection(MSM.linear(modifiers=("W1",))))
    frozen = LearnedLaw(
        generators=(Generator("cubic", outcome=_cubic, treatment=LogisticRegression()),),
        bandwidth=1.0,
    ).fit(fit)
    truth = frozen.truth("msm[a:W1]", variance_target=1e-6)
    rows, w = frozen.sampler.draw(np.random.default_rng(9), 400_000)
    source = np.asarray(fit.data.covariates, dtype=float)[rows]

    def projected(modifier: np.ndarray) -> float:
        design = [
            np.column_stack([np.ones(len(w)), np.full(len(w), a), modifier, a * modifier])
            for a in (0.0, 1.0)
        ]
        target = np.concatenate([_cubic(a, w) for a in (0.0, 1.0)])
        return float(np.linalg.lstsq(np.vstack(design), target, rcond=None)[0][3])

    brute = projected(w[:, 0])
    assert truth.value == pytest.approx(brute, abs=0.02)
    assert abs(projected(source[:, 0]) - brute) > 0.3


# ---------------------------------------------------------------------- 3. truth variance


def test_truth_variance_matches_the_spread_over_populations(continuous: Any) -> None:
    frozen = _known(bandwidth=1.0).fit(continuous)
    truths = [frozen.truth("ate", variance_target=np.inf, seed=seed) for seed in range(200)]
    values = np.array([item.value for item in truths])
    reported = float(np.mean([item.variance for item in truths]))
    observed = float(values.var(ddof=1))
    # The sample variance over 200 populations has relative SD sqrt(2/199) ~ 0.10.
    low, high = stats.chi2.ppf([0.0005, 0.9995], 199) / 199
    assert low <= observed / reported <= high


def test_ratio_truth_variance_is_the_delta_method_spread() -> None:
    ratio = _fit(_frame(300, binary=True), RiskRatio())
    frozen = LearnedLaw(generators=(Generator("weak", kind="weak"),), bandwidth=1.0).fit(ratio)
    truths = [frozen.truth("rr", variance_target=np.inf, seed=seed) for seed in range(200)]
    values = np.array([item.reading_value for item in truths])
    reported = float(np.mean([item.variance for item in truths]))
    low, high = stats.chi2.ppf([0.0005, 0.9995], 199) / 199
    assert low <= float(values.var(ddof=1)) / reported <= high


# ---------------------------------------------------------------------- 4. adaptive N


def test_population_stops_at_the_target_and_streams_exactly(continuous: Any) -> None:
    frozen = _known(bandwidth=1.0).fit(continuous)
    loose = frozen.truth("ate", variance_target=np.inf)
    assert loose.points == 20 * 300 and not loose.ceiling
    target = loose.variance / 3.0
    tight = frozen.truth("ate", variance_target=target)
    assert tight.variance <= target and tight.points > loose.points
    # One fewer chunk would not have reached the target.
    previous = frozen.truth("ate", variance_target=target, max_points=tight.points - 20 * 300)
    assert previous.ceiling and previous.points == tight.points - 20 * 300
    assert previous.variance > target
    capped = frozen.truth("ate", variance_target=1e-12, max_points=3 * 20 * 300)
    assert capped.ceiling and capped.points <= 3 * 20 * 300


def test_streamed_sums_equal_a_one_shot_mean(continuous: Any) -> None:
    frozen = _known(bandwidth=1.0).fit(continuous)
    # Three chunks: the target sits between the variance after two and after three.
    one = frozen.truth("ate", variance_target=np.inf, seed=3).variance
    truth = frozen.truth("ate", variance_target=one / 2.5, seed=3)
    assert truth.points == 3 * 20 * 300
    rng = np.random.default_rng(np.random.SeedSequence([3, 7130]))
    effects = []
    for _ in range(3):
        rows, w = frozen._points(rng, 20 * 300)
        probabilities = frozen.probabilities(w, rows)
        frozen._treatment(rng, probabilities)
        effects.append(frozen.mean(1.0, w) - frozen.mean(0.0, w))
    assert truth.value == pytest.approx(float(np.concatenate(effects).mean()), abs=1e-10)


def test_ideal_pass_rates_follow_the_dropped_readings() -> None:
    every = {"bias", "se_ratio", "coverage"}
    assert ideal_pass_rate([every], [False]) == pytest.approx(0.927)
    assert ideal_pass_rate([every], [True]) == pytest.approx(0.904)
    assert ideal_pass_rate([{"se_ratio", "coverage"}], [True]) == pytest.approx(0.967)
    assert ideal_pass_rate([{"se_ratio"}], [True]) == pytest.approx(0.968)
    assert ideal_pass_rate([{"bias"}], [True]) == pytest.approx(0.934)
    assert ideal_pass_rate([{"bias"}], [False]) == pytest.approx(0.956)
    with pytest.raises(ValueError, match="no ideal pass rate"):
        ideal_pass_rate([{"bias", "coverage"}], [True])
    assert ideal_pass_rate([every, every], [True, True]) == pytest.approx(0.904**2)


def test_ideal_pass_rates_match_band_readings_on_an_ideal_pipeline() -> None:
    # The pinned constants against a fresh computation: unbiased, exact SE, R = 400, the
    # truth's error drawn at the stopping V_T = 0.1 s^2 / R. 2000 replications put the Monte
    # Carlo SE near 0.006, so the tolerance is about three of them.
    rng = np.random.default_rng(23)
    bands = EquivalenceBands()
    r, reps, v_t = 400, 2000, 0.1 / 400
    every = bias = 0
    for _ in range(reps):
        readings = band_readings(
            rng.normal(size=r),
            np.ones(r),
            float(rng.normal(scale=np.sqrt(v_t))),
            bands,
            truth_variance=v_t,
            truth_in_coverage=False,
        )
        bias += readings[0].inside
        every += all(reading.inside for reading in readings)
    assert every / reps == pytest.approx(
        ideal_pass_rate([{"bias", "se_ratio", "coverage"}], [True]), abs=0.02
    )
    assert bias / reps == pytest.approx(ideal_pass_rate([{"bias"}], [True]), abs=0.02)


def test_an_ideal_pipeline_passes_bias_at_the_stopping_variance() -> None:
    rng = np.random.default_rng(0)
    bands = EquivalenceBands()
    r = 400
    v_t = 0.1 / r
    passes = 0
    replications = 2000
    for _ in range(replications):
        truth_error = rng.normal(scale=np.sqrt(v_t))
        estimates = rng.normal(size=r)
        readings = band_readings(
            estimates, np.ones(r), truth_error, bands, truth_variance=v_t, truth_in_coverage=False
        )
        passes += readings[0].inside
    rate = passes / replications
    low, high = stats.binom.interval(0.99, replications, 0.93)
    assert low / replications <= rate <= high / replications


# ---------------------------------------------------------------------- 5. readings


def test_truth_variance_stays_out_of_the_coverage_count() -> None:
    bands = EquivalenceBands()
    # Two draws lie between 1.96 and 1.96 sqrt(1.01) of the truth.
    estimates = np.array([1.965, -1.965, 0.5, -0.5, 2.5, 0.0])
    errors = np.ones(6)
    kept = band_readings(
        estimates, errors, 0.0, bands, truth_variance=0.01, truth_in_coverage=False
    )
    widened = band_readings(estimates, errors, 0.0, bands, truth_variance=0.01)
    plain = band_readings(estimates, errors, 0.0, bands)
    assert kept[2].estimate == plain[2].estimate == 3 / 6
    # Mutation: the widened count is what the keyword removes.
    assert widened[2].estimate == 5 / 6
    # The bias interval is widened either way.
    assert kept[0].upper - kept[0].lower > plain[0].upper - plain[0].lower


# ---------------------------------------------------------------------- 6. noise centring


def test_pool_mean_is_subtracted() -> None:
    rng = np.random.default_rng(0)
    means = np.linspace(0.0, 1.0, 400)
    residuals = rng.normal(size=400) + 0.7
    pool = _Pool.build(means, residuals, np.arange(400))
    mu = np.full(200_000, 0.5)
    drawn = pool.draw(rng, mu)
    assert abs(drawn.mean()) < 0.01
    # Mutation: without the subtraction the mean is the pool's mean, about 0.7.
    starts = pool.starts(mu[:1])
    assert pool.window_mean(starts)[0] > 0.3


def test_bounded_mean_is_the_exact_pool_average() -> None:
    rng = np.random.default_rng(1)
    means = np.linspace(0.0, 1.0, 300)
    residuals = rng.normal(scale=0.4, size=300)
    pool = _Pool.build(means, residuals, np.arange(300))
    mu = np.array([0.95])
    exact = pool.clipped_mean(mu, mu, (0.0, 1.0))[0]
    draws = np.clip(0.95 + pool.draw(rng, np.full(1_000_000, 0.95)), 0.0, 1.0)
    assert exact == pytest.approx(float(draws.mean()), abs=3e-3)


def test_bounded_mean_skips_unclipped_points_and_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    means = np.linspace(0.0, 1.0, 400)
    residuals = rng.normal(scale=0.3, size=400)
    pool = _Pool.build(means, residuals, np.arange(400))
    mu = np.linspace(0.0, 1.0, 257)
    starts = pool.starts(mu)
    window = pool.residuals[starts[:, None] + np.arange(pool.k)[None, :]]
    dense = np.clip(mu[:, None] + window - pool.window_mean(starts)[:, None], -0.2, 1.2).mean(1)
    monkeypatch.setattr("cleverly.validation._learned_law._CLIP_BLOCK_CELLS", 3 * pool.k)
    assert np.allclose(pool.clipped_mean(mu, mu, (-0.2, 1.2)), dense, atol=1e-12)
    # Bounds no residual reaches return the means unchanged.
    assert np.array_equal(pool.clipped_mean(mu, mu, (-30.0, 30.0)), mu)


def test_tied_means_give_one_pool() -> None:
    means = np.repeat([0.0, 1.0], 50)
    pool = _Pool.build(means, np.arange(100.0), np.arange(100))
    starts = pool.starts(np.array([0.0, 0.0, 1.0]))
    assert starts[0] == starts[1]
    assert np.all(pool.index[starts[0] : starts[0] + pool.k] < 50)


# ---------------------------------------------------------------------- 7. heteroscedasticity


def test_local_pool_keeps_the_spread_of_the_noise() -> None:
    rng = np.random.default_rng(2)
    n = 5000
    means = np.sort(rng.uniform(0.0, 1.0, n))
    residuals = rng.normal(size=n) * (0.5 + means)  # the SD triples across the range
    pool = _Pool.build(means, residuals, np.arange(n))
    for low, high in ((0.0, 0.1), (0.9, 1.0)):
        mu = rng.uniform(low, high, 100_000)
        expected = float(np.sqrt(np.mean((0.5 + mu) ** 2)))
        assert pool.draw(rng, mu).std() == pytest.approx(expected, rel=0.1)
        # Mutation: one global pool gives every decile the global SD, outside 10%.
        assert residuals.std() != pytest.approx(expected, rel=0.1)


# ---------------------------------------------------------------------- 8. smoothing


@pytest.mark.parametrize("dimension", [2, 4, 8])
@pytest.mark.parametrize("lognormal", [False, True])
@pytest.mark.parametrize("cells", [False, True])
def test_bandwidth_reaches_the_sibling_share(dimension: int, lognormal: bool, cells: bool) -> None:
    rng = np.random.default_rng(dimension)
    n = 1000
    x = rng.normal(size=(n, dimension))
    if lognormal:
        x = np.exp(x)
    if cells:
        x = np.column_stack([x, rng.integers(0, 2, size=(n, 2)).astype(float)])
    sampler, info = _covariate_sampler(x, "smoothed", 0.10, None)
    assert info["sibling_share"] <= 0.10 + 1e-12
    assert not info["capped"]
    drawn = sampler.draw(np.random.default_rng(1), n)[1]
    assert np.unique(drawn, axis=0).shape[0] == n


def test_smoothing_keeps_each_cell_mean_and_mixes_the_covariance() -> None:
    rng = np.random.default_rng(3)
    n = 4000
    cell = rng.integers(0, 2, size=n).astype(float)
    x = rng.normal(size=(n, 2)) + 3.0 * cell[:, None]
    covariates = np.column_stack([x, cell])
    sampler, _ = _covariate_sampler(covariates, "smoothed", 0.10, 0.8)
    _, drawn = sampler.draw(np.random.default_rng(4), 400_000)
    for label in (0.0, 1.0):
        members = drawn[:, 2] == label
        source = x[cell == label]
        np.testing.assert_allclose(drawn[members, :2].mean(axis=0), source.mean(axis=0), atol=0.02)
        pooled = sampler.chol @ sampler.chol.T
        expected = (np.cov(source.T) + 0.64 * pooled) / 1.64
        np.testing.assert_allclose(np.cov(drawn[members, :2].T), expected, atol=0.03)
    # Mutation: centring at the global mean moves each cell's mean.
    shifted = covariates.copy()
    global_mean = x.mean(axis=0)
    moved = global_mean + (x - global_mean) / np.sqrt(1.64)
    assert abs(moved[cell == 1.0].mean() - x[cell == 1.0].mean()) > 0.3
    del shifted


def test_bandwidth_zero_keeps_duplicates_and_the_cap_is_reported() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(500, 2))
    sampler, _ = _covariate_sampler(x, "smoothed", 0.10, 0.0)
    drawn = sampler.draw(np.random.default_rng(1), 500)[1]
    assert np.unique(drawn, axis=0).shape[0] < 400
    wide = np.column_stack([rng.normal(size=(800, 8)), rng.integers(0, 2, size=(800, 2))])
    _, info = _covariate_sampler(wide.astype(float), "smoothed", 0.01, None)
    assert info["capped"] == 1.0 and info["sibling_share"] > 0.01


def test_the_cap_sentence_reaches_the_law_notes() -> None:
    # A test-only epsilon of 0.01 on a four-cell law at d_c = 8 reaches the cap at twice
    # Scott's bandwidth; the fitted law must say so in its notes.
    rng = np.random.default_rng(3)
    frame = _frame(800, seed=3, cells=True)
    for j in range(6):
        frame[f"V{j}"] = rng.normal(size=800)
    frame["C"] = rng.integers(0, 2, size=800).astype(float)
    frozen = _known(epsilon=0.01).fit(_fit(frame))
    assert frozen.smoothing["capped"] == 1.0
    assert any("were not reduced to epsilon" in note for note in frozen.notes)
    assert not any("epsilon" in note for note in _known().fit(_fit(frame)).notes)


def test_atoms_are_kept_and_values_reflected_into_range() -> None:
    rng = np.random.default_rng(6)
    x = np.abs(rng.normal(size=(1000, 2)))
    x[:200, 0] = 0.0  # an atom on 20% of rows
    sampler, _ = _covariate_sampler(x, "smoothed", 0.10, 1.0)
    rows, drawn = sampler.draw(np.random.default_rng(2), 100_000)
    from_atom = x[rows, 0] == 0.0
    assert np.all(drawn[from_atom, 0] == 0.0)
    assert drawn[:, 0].min() >= 0.0 and drawn[:, 0].max() <= x[:, 0].max()
    assert drawn[:, 1].min() >= x[:, 1].min() and drawn[:, 1].max() <= x[:, 1].max()


# ---------------------------------------------------------------------- 9. known mechanism


def _randomized(n: int, *, varying: bool) -> Any:
    rng = np.random.default_rng(7)
    w = rng.normal(size=(n, 2))
    p = _expit(w[:, 0]) if varying else np.full(n, 0.4)
    a = (rng.random(n) < p).astype(int)
    frame = pd.DataFrame(
        {
            "W1": w[:, 0],
            "W2": w[:, 1],
            "A": a,
            "p1": p,
            "p0": 1.0 - p,
            "Y": w[:, 1] + a + rng.normal(size=n),
        }
    )
    design = PointTreatment(
        outcome="Y",
        treatment="A",
        adjustment=("W1", "W2"),
        treatment_probabilities={1: "p1", 0: "p0"},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                cross_fit=False,
                random_state=1,
                g_bounds=(0.001, 0.999),
            )
        )


def test_known_mechanism_is_carried_or_refused() -> None:
    constant = _randomized(300, varying=False)
    frozen = _known(bandwidth=1.0).fit(constant)
    drawn = frozen.draw(300, 1)
    np.testing.assert_allclose(np.asarray(drawn.known_treatment.values)[:, -1], 0.4)
    varying = _randomized(300, varying=True)
    with pytest.raises(CapabilityError) as caught:
        _known().fit(varying)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "covariates='empirical'" in str(caught.value)
    _known(covariates="empirical").fit(varying).draw(300, 1)


# ---------------------------------------------------------------------- 10. knobs


def test_overlap_doubles_the_logit_before_the_clip(continuous: Any) -> None:
    plain = _known(covariates="empirical").fit(continuous)
    doubled = _known(covariates="empirical", overlap=2.0).fit(continuous)
    w = np.asarray(continuous.data.covariates, dtype=float)
    g = plain.probabilities(w, np.arange(300))[:, 1]
    g2 = doubled.probabilities(w, np.arange(300))[:, 1]
    raw = plain.treatment_model.predict_proba(w)[:, 1]
    np.testing.assert_allclose(g, np.clip(raw, *plain.bounds), atol=1e-12)
    expected = np.clip(_expit(2.0 * np.log(raw / (1.0 - raw))), *plain.bounds)
    np.testing.assert_allclose(g2, expected, atol=1e-12)


def test_effect_knob_sets_the_truth_and_keeps_the_pool_index(continuous: Any, binary: Any) -> None:
    frozen = _known(covariates="empirical", effect=0.37).fit(continuous)
    assert frozen.truth("ate").value == pytest.approx(0.37, abs=1e-12)
    w = np.asarray(continuous.data.covariates, dtype=float)
    np.testing.assert_allclose(frozen.pre_knob_mean(1.0, w), _linear(1.0, w))
    logit = LearnedLaw(
        generators=(Generator("weak", kind="weak"),), covariates="empirical", effect=0.5
    ).fit(binary)
    w = np.asarray(binary.data.covariates, dtype=float)
    base = logit.mean(0.0, w)
    expected = float((_expit(np.log(base / (1.0 - base)) + 0.5) - base).mean())
    assert logit.truth("ate").value == pytest.approx(expected, abs=1e-9)


def test_the_effect_knob_keeps_the_noise_of_the_pre_knob_mean(continuous: Any) -> None:
    # The noise is drawn from the pool window at the pre-knob mean, so the effect knob moves
    # the outcome by exactly the effect and leaves the noise of each unit unchanged.
    plain = _known(covariates="empirical").fit(continuous)
    shifted = _known(covariates="empirical", effect=2.5).fit(continuous)
    w = np.asarray(continuous.data.covariates, dtype=float)
    treated = np.ones(w.shape[0])
    before = plain._outcome(np.random.default_rng(9), treated, w) - plain.mean(1.0, w)
    after = shifted._outcome(np.random.default_rng(9), treated, w) - shifted.mean(1.0, w)
    np.testing.assert_allclose(after, before, atol=1e-12)
    # Mutation: indexing the pool by the post-knob mean draws other residuals.
    moved = shifted.pools[1.0].draw(np.random.default_rng(9), shifted.mean(1.0, w))
    assert np.max(np.abs(moved - before)) > 0.1


def test_user_residuals_reach_only_a_callable_outcome(continuous: Any) -> None:
    # A learner generator's pool is indexed by its own fitted mean, so it keeps its own
    # out-of-fold residuals and says so; the callable generator takes the user's.
    zeros = np.zeros(300)
    weak = (Generator.weak(),)
    plain = LearnedLaw(generators=weak, covariates="empirical").fit(continuous)
    given = LearnedLaw(generators=weak, covariates="empirical", residuals=zeros).fit(continuous)
    assert any("residuals= applies to a callable outcome only" in note for note in given.notes)
    assert np.array_equal(plain.draw(200, 3).outcome, given.draw(200, 3).outcome)
    # Control: the callable generator does take them, so its draws lose their noise.
    known = _known(covariates="empirical", residuals=zeros).fit(continuous)
    drawn = known.draw(200, 3)
    w = np.asarray(drawn.covariates, dtype=float)
    a = np.asarray(drawn.treatment, dtype=float)
    assert np.allclose(
        np.asarray(drawn.outcome, dtype=float), _linear(1.0, w) * a + _linear(0.0, w) * (1 - a)
    )


# ---------------------------------------------------------------------- 11. callable and export


def test_callable_outcome_draws_refit_and_export(continuous: Any) -> None:
    frozen = _known(covariates="empirical").fit(continuous)
    assert any("callable" in note for note in frozen.notes)
    drawn = frozen.draw(300, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refitted = continuous.estimator.refit(drawn, random_state=1)
    assert np.isfinite(refitted["ate"].psi)
    dgp = frozen.as_dgp("ate", variance_target=1e-6)
    frame, truth = dgp(200, 1)
    assert truth == {"ate": frozen.truth("ate").value}
    assert set(frame.columns) >= {"W1", "W2", "A", "Y"}


def test_as_dgp_runs_in_a_coverage_study(continuous: Any) -> None:
    frozen = _known(covariates="empirical").fit(continuous)
    study = CoverageStudy(
        dgp=frozen.as_dgp("ate", variance_target=1e-6),
        estimator=lambda: TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            random_state=0,
        ),
        n=200,
        n_replicates=3,
        estimands=("ate",),
        fit_kwargs={"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]},
        seed=1,
    ).run()
    truth = frozen.truth("ate").value
    assert len(study.replications) == 3
    assert all(record.truth == truth for record in study.replications)


# ---------------------------------------------------------------------- 12. two-sample tests


def test_two_sample_null_rate_and_power() -> None:
    # A fast classifier for the 400-seed null; the gradient-boosting default for one case.
    fast = LogisticRegression()
    rejections = 0
    seeds = 400
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        left = rng.normal(size=(150, 3))
        right = rng.normal(size=(150, 3))
        test = _two_sample("x", "g", left, right, np.arange(150), seed, classifier=fast)
        rejections += test.p_value < 0.05
    low, high = stats.binom.interval(0.99, seeds, 0.05)
    assert low <= rejections <= high
    rng = np.random.default_rng(1)
    with threadpool_limits(1):
        boosted = _two_sample(
            "x", "g", rng.normal(size=(300, 2)), rng.normal(size=(300, 2)), np.arange(300), 2
        )
        shifted = _two_sample(
            "x", "g", rng.normal(size=(400, 2)), rng.normal(size=(400, 2)) + 0.6, np.arange(400), 1
        )
    assert boosted.p_value > 0.001
    assert shifted.p_value < 1e-3


def test_weak_baseline_rejects_on_a_nonlinear_law() -> None:
    rng = np.random.default_rng(8)
    n = 800
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < _expit(w[:, 0])).astype(int)
    y = np.sin(3 * w[:, 1]) * 3 + a + rng.normal(scale=0.3, size=n)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    fit = _fit(frame)
    weak = LearnedLaw(generators=(Generator.weak(),), bandwidth=0.5).fit(fit)
    with threadpool_limits(1):
        by_test = {test.on: test for test in weak.realism(seed=0)}
    assert by_test["(W_real, A, Y)"].p_value < 0.01


def test_smoothed_refused_kinds_are_pinned() -> None:
    assert set(SMOOTHED_REFUSED_KINDS) == {"projection"}


# ---------------------------------------------------------------------- 17. declarations


def _refused(law: LearnedLaw, result: Any) -> CapabilityError:
    with pytest.raises(CapabilityError) as caught:
        law.fit(result)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    return caught.value


def test_declarations_the_law_cannot_honour_are_refused(binary: Any) -> None:
    known = _randomized(300, varying=False)
    # The overlap knob would be silently dropped beside a known mechanism.
    assert "overlap" in str(_refused(_known(overlap=2.0), known))
    # A user's sampler draws points with no source row to carry the mechanism from.
    sampler = _known(covariates=lambda n, rng: rng.normal(size=(n, 2)))
    assert "source row" in str(_refused(sampler, known))
    # One effect for a categorical arm.
    frame = _frame(300)
    frame["A"] = np.random.default_rng(1).integers(0, 3, 300)
    three = _fit(frame, CounterfactualMean())
    assert "each non-reference arm" in str(_refused(_known(effect=0.3), three))
    # A regressor in a slot that needs probabilities: the treatment, and a binary outcome.
    regressor = Generator("bad", outcome=_linear, treatment=LinearRegression())
    assert "treatment learner" in str(_refused(LearnedLaw(generators=(regressor,)), binary))
    outcome = Generator("bad", outcome=LinearRegression(), treatment=LogisticRegression())
    assert "outcome learner" in str(_refused(LearnedLaw(generators=(outcome,)), binary))
    # A residual vector must hold one finite residual per row.
    assert "one finite out-of-sample residual per row" in str(
        _refused(_known(residuals=np.zeros(301)), binary)
    )
    # A user's sampler cannot carry a stratum with its drawn point.
    stratified = _frame(300)
    stratified["V"] = (stratified["W1"] > 0).astype(float)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "V"), strata=("V",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_stratum = (
            CausalStudy(stratified, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=False,
                random_state=1,
            )
        )
    drawn = _known(covariates=lambda n, rng: rng.normal(size=(n, 3)))
    assert "stratum" in str(_refused(drawn, by_stratum))


def test_a_smoothed_target_refusal_comes_before_any_refit(
    continuous: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pretend the ATE's kind could not be valued at a smoothed point: planned_refits, which
    # fits nothing, must already refuse it, and the empirical law must not.
    kind = _known(bandwidth=1.0).fit(continuous).target("ate").kind
    monkeypatch.setitem(SMOOTHED_REFUSED_KINDS, kind, "a test reason")
    with pytest.raises(CapabilityError) as caught:
        planned_refits(
            continuous, tests=("learned_plasmode",), learned_law=_known(), n_replicates=400
        )
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "a test reason" in str(caught.value)
    planned_refits(
        continuous,
        tests=("learned_plasmode",),
        learned_law=_known(covariates="empirical"),
        n_replicates=400,
    )


def test_a_generator_matching_a_default_library_member_is_noted() -> None:
    # An analysis on the default library (outcome_learner=None) still meets the same-learner
    # warning when a generator uses one of that library's members, whatever its seed.
    from types import SimpleNamespace

    from sklearn.base import clone

    from cleverly.learners.library import default_library
    from cleverly.validation._learned_law import _same_learner_notes

    member = clone(default_library("regression")[1][1]).set_params(random_state=77)
    result = SimpleNamespace(
        estimator=SimpleNamespace(outcome_learner=None, treatment_learner=LogisticRegression())
    )
    generator = Generator("mine", outcome=member, treatment=LogisticRegression(C=0.5))
    notes = _same_learner_notes(result, generator, binary=False)
    assert len(notes) == 1 and "outcome learner is the analysis's own" in notes[0]
    other = Generator("other", outcome=LinearRegression(), treatment=LogisticRegression(C=0.5))
    assert _same_learner_notes(result, other, binary=False) == []


def test_a_target_that_closes_over_the_rows_is_refused_before_any_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A stochastic intervention whose density is an array of the fit's own rows has no value
    # at a drawn point; the plasmode must say so before its first refit.
    import importlib

    from cleverly import RegimeMean
    from cleverly.interventions import Stochastic
    from cleverly.validation import refute

    share = np.random.default_rng(0).uniform(0.2, 0.8, size=300)
    policy = Stochastic(
        name="rows",
        density_kind="known",
        density_fn=lambda frame: np.column_stack([1.0 - share, share]),
    )
    fit = _fit(_frame(300), RegimeMean((policy,)))
    refute_module = importlib.import_module("cleverly.validation.refute")

    def no_refit(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a refit ran before the refusal")

    monkeypatch.setattr(refute_module, "_run_empirical_refits", no_refit)
    # The empirical law's truth is exact on the fit's rows, yet every bootstrap draw would
    # read the array by position, not by source row: refused there too.
    for law in (_known(), _known(covariates="empirical")):
        with pytest.raises(CapabilityError) as caught:
            refute(
                fit,
                estimand=next(iter(fit.estimates)),
                tests=("learned_plasmode",),
                n_replicates=10,
                learned_law=law,
            )
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        assert "different estimand on every draw" in str(caught.value)
        # The plan and the preflight give the same record, and so does the law's own truth.
        with pytest.raises(CapabilityError) as planned:
            planned_refits(
                fit,
                estimand=next(iter(fit.estimates)),
                tests=("learned_plasmode",),
                n_replicates=10,
                learned_law=law,
            )
        assert planned.value.refusal == caught.value.refusal
    with pytest.raises(CapabilityError, match="different estimand on every draw"):
        _known(covariates="empirical").fit(fit).truth(next(iter(fit.estimates)))
    checks = fit.diagnostics.learners(checks=("calibration", "plasmode"), n_replicates=10)
    assert checks["plasmode"].status == "refused"
    assert checks["calibration"].status == "ran"
    # Control: the same policy written as a function of the covariate frame follows its rows.
    from cleverly.validation._learned_law import row_order_refusal

    framed = Stochastic(
        name="framed",
        density_kind="known",
        density_fn=lambda frame: np.column_stack([1.0 - _expit(frame["W1"]), _expit(frame["W1"])]),
    )
    follows = _fit(_frame(300), RegimeMean((framed,)))
    alias = next(iter(follows.estimates))
    assert row_order_refusal(follows, alias) is None
    assert np.isfinite(_known(covariates="empirical").fit(follows).truth(alias).value)


def test_a_crossing_reading_is_reported_not_shown_inside(
    continuous: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deliberate mutation of the band readings (plan review 14, m4): a bias interval that
    # crosses the band's upper edge must read "not shown inside" in the report, never "outside",
    # and an interval wholly beyond it must read "outside".
    from dataclasses import replace

    from cleverly.validation import _learned_plasmode, refute

    def moved(shift: float) -> Any:
        def readings(*args: Any, **kwargs: Any) -> Any:
            shown = band_readings(*args, **kwargs)
            first = shown[0]
            edge = first.band[1]
            return (
                replace(first, lower=edge - 0.01 + shift, upper=edge + 0.01 + shift, inside=False),
                *shown[1:],
            )

        return readings

    for shift, place in ((0.0, "not shown inside"), (0.5, "outside")):
        monkeypatch.setattr(_learned_plasmode, "band_readings", moved(shift))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            test = refute(
                continuous,
                estimand="ate",
                tests=("learned_plasmode",),
                learned_law=_known(),
                n_replicates=10,
                random_state=3,
                # Calibrated at 10 draws, so the licence sentence prints too.
                outcome_bands=EquivalenceBands(minimum_draws=10),
            ).tests[0]
        sentence = "standardized bias (the bias over the standard deviation of the draws) "
        assert sentence + ("is not shown inside" if shift == 0.0 else "lies outside") in (
            test.scope_sentence
        )
        label = test.detail.split("; ")[0]
        assert label.startswith("known: standardized bias"), test.detail
        assert f"] {place} [" in label
        if place == "not shown inside":
            assert "] outside [" not in label
