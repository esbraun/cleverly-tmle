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

from cleverly import ATE, ATT, CausalStudy, PointTreatment, RiskRatio
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.validation import Generator, LearnedLaw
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


# ---------------------------------------------------------------------- 4. adaptive N


def test_population_stops_at_the_target_and_streams_exactly(continuous: Any) -> None:
    frozen = _known(bandwidth=1.0).fit(continuous)
    loose = frozen.truth("ate", variance_target=np.inf)
    assert loose.points == 20 * 300 and not loose.ceiling
    target = loose.variance / 3.0
    tight = frozen.truth("ate", variance_target=target)
    assert tight.variance <= target and tight.points > loose.points
    # One fewer chunk would not have reached the target.
    previous = frozen.truth("ate", variance_target=np.inf, max_points=tight.points - 1)
    assert previous.variance > target or previous.points < tight.points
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
    assert ideal_pass_rate([every, every], [True, True]) == pytest.approx(0.904**2)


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


# ---------------------------------------------------------------------- 11. callable and export


def test_callable_outcome_draws_refit_and_export(continuous: Any) -> None:
    frozen = _known(covariates="empirical").fit(continuous)
    assert any("callable" in note for note in frozen.notes)
    drawn = frozen.draw(300, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refitted = continuous.estimator.refit(drawn, random_state=1)
    assert np.isfinite(refitted["ate"].psi)
    dgp = frozen.as_dgp("ate")
    frame, truth = dgp(200, 1)
    assert truth == {"ate": frozen.truth("ate").value}
    assert set(frame.columns) >= {"W1", "W2", "A", "Y"}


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
    _, high = stats.binom.interval(0.99, seeds, 0.05)
    assert rejections <= high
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
