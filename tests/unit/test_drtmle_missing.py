"""The separate randomized missing-outcome DR-TMLE construction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn.linear_model
from sklearn.base import BaseEstimator

import cleverly.estimators.targeting as targeting
from cleverly import AssessmentStatus, CapabilityError, DataError, PositivityWarning, load
from cleverly._summary import vocabulary
from cleverly.estimators import DRTMLE
from cleverly.estimators._nuisance import Propensity
from cleverly.estimators.reduced import MissingOutcomeReducedSet
from cleverly.estimators.tmle import build_submodel, correction_parts
from cleverly.fluctuation.iterative import InitialFit
from cleverly.inference.influence import missing_outcome_correction_parts
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.sensitivity._simulated_confounding_request import (
    _MISSING_OUTCOME_REFUSAL,
    _fit_wide_refusal,
)
from cleverly.validation.drtmle import MARGIN_ACTIVE
from tests.unit._confounding_support import forbid_draw_and_refit
from tests.unit._natural_course_support import NeverFit, never_fit_learners


def _trial(n: int = 320, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, 0.5, size=n).astype(float)
    pi = 1.0 / (1.0 + np.exp(-(-0.1 + 0.4 * a + 0.3 * w1)))
    observed = rng.binomial(1, pi, size=n).astype(float)
    y = 0.8 + 1.1 * a + 0.4 * w1 - 0.2 * w2 + rng.normal(scale=0.6, size=n)
    y[observed == 0.0] = np.nan
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Delta": observed, "Y": y})


def _binary_trial(n: int = 100, seed: int = 13) -> pd.DataFrame:
    """A trial shaped like :func:`_trial`, with a binary outcome instead of a Gaussian one.

    The cross-fit refusals below are about the DR-TMLE missing-outcome construction, not
    about the outcome's scale. A cross-fitted, continuous, unbounded ``Y`` meets the
    package's generic cross-fitted-scale refusal first, so it never reaches the
    construction-specific one under test here. A binary outcome needs no declared
    ``q_bounds`` and keeps every other feature of the trial.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, 0.5, size=n).astype(float)
    pi = 1.0 / (1.0 + np.exp(-(-0.1 + 0.4 * a + 0.3 * w1)))
    observed = rng.binomial(1, pi, size=n).astype(float)
    p = 1.0 / (1.0 + np.exp(-(0.8 + 1.1 * a + 0.4 * w1 - 0.2 * w2)))
    y = rng.binomial(1, p).astype(float)
    y[observed == 0.0] = np.nan
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Delta": observed, "Y": y})


def _with_arms(frame: pd.DataFrame, arms: int) -> pd.DataFrame:
    """``frame`` at two arms, or with every third row moved to a third arm ``2.0``."""
    if arms == 2:
        return frame
    return frame.assign(A=np.where(np.arange(len(frame)) % 3 == 0, 2.0, frame["A"]))


def _uniform(n: int, arms: int) -> np.ndarray:
    """Known equal allocation, ``(n,)`` at two arms and ``(n, K)`` above."""
    return np.full(n, 0.5) if arms == 2 else np.full((n, arms), 1.0 / arms)


ARMS = pytest.mark.parametrize("arms", [2, 3])


def _pinched_trial(n: int = 400, seed: int = 5) -> pd.DataFrame:
    """A trial whose *observation* mechanism is pinched and whose randomization is not.

    Three things are arranged, and each is asserted rather than assumed, because a fixture
    where the *wrong* truncation is doing the work would pass while measuring nothing.

    ``A`` is a fair coin independent of ``W``, so ``g-hat`` sits near a half and the
    treatment bounds have nothing to do on either arm.  ``pi`` is driven hard by ``W1``,
    so a fifth of ``P(Delta=1|A,W)`` falls below ``nuisance_bound`` and the observation
    tilt exits against its floor.

    **``Y`` deliberately does not depend on ``W1``.**  ``gamma_Delta`` is a regression of
    the observation indicator on ``Qbar-hat``, so an outcome that tracked ``W1`` would
    carry the pinch straight into the reduction and make ``gr1_margin`` active too -- and
    that column existed before this fixture did, so a bound-active verdict would no longer
    be evidence about the observation mechanism.  With ``W1`` out of the outcome the
    reduction stays well inside its bounds and the only active truncations are the two
    this fixture is for.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, 0.5, size=n).astype(float)
    pi = 1.0 / (1.0 + np.exp(-(-0.2 + 1.8 * w1)))
    observed = rng.binomial(1, pi, size=n).astype(float)
    y = 0.8 + 1.1 * a - 0.2 * w2 + rng.normal(scale=0.6, size=n)
    y[observed == 0.0] = np.nan
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Delta": observed, "Y": y})


def _estimator(**settings: object) -> DRTMLE:
    defaults: dict[str, object] = {
        "randomized": True,
        "cross_fit": False,
        "outcome_learner": sklearn.linear_model.LinearRegression(),
        "treatment_learner": sklearn.linear_model.LogisticRegression(max_iter=1000),
        "missingness_learner": sklearn.linear_model.LogisticRegression(max_iter=1000),
        "reduced_outcome_learner": sklearn.linear_model.LinearRegression(),
        "reduced_mechanism_residual_learner": sklearn.linear_model.LinearRegression(),
        "reduced_treatment_learner": sklearn.linear_model.LogisticRegression(max_iter=1000),
        "simultaneous": False,
        "random_state": 0,
        "estimands": ("ate", "ey1", "ey0"),
    }
    return DRTMLE(**{**defaults, **settings})  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def randomized_fit():
    return (
        _estimator()
        .fit(
            _trial(),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )
        .single()
    )


@pytest.fixture(scope="module")
def pinched_observation_fit():
    """A fit whose observation mechanism is bound-active and whose treatment one is not."""
    with pytest.warns(PositivityWarning):
        return (
            _estimator(nuisance_bound=0.15)
            .fit(
                _pinched_trial(),
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
                delta="Delta",
            )
            .single()
        )


def test_randomized_missing_outcomes_solve_the_reported_equations(randomized_fit) -> None:
    assert randomized_fit.diagnostics.score_equations().passed
    check = randomized_fit.diagnostics.corrections()
    assert check.passed
    assert {row.equation for row in check.rows} == {"D*_A", "D*_M", "D*_Y"}
    assert len(check.rows) == 6


@ARMS
def test_randomized_trace_prices_each_returned_round(monkeypatch, arms: int) -> None:
    """Only Q excludes missing outcomes. Observation scores every assigned row."""

    def capture(name: str) -> list[Any]:
        solve = getattr(targeting, name)
        fits = []

        def record(*args, **kwargs):
            fit = solve(*args, **kwargs)
            fits.append(fit)
            return fit

        monkeypatch.setattr(targeting, name, record)
        return fits

    outcomes = capture("_solve_reduction_outcome")
    treatments = capture("_solve_missing_treatment_mechanism")
    observations = capture("_solve_missing_observation_mechanism")
    frame = _with_arms(_trial(), arms)
    frame["weight"] = np.where(frame["W1"] > 0, 1.5, 0.75)
    tol = 1e-10
    result = (
        _estimator(estimands=("ate",), max_outer=3, tol=tol)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            weights="weight",
        )
        .single()
    )
    data = result.data
    fit = result.repeats[0].fluctuations["mean"]
    record = fit.reduction
    assert record.rounds == len(record.trace) == 3
    assert record.closing == 0 and record.exit_reason == "cap"
    assert all(max(row[1:4]) > tol for row in record.trace)
    observed = data.observed
    y = result.nuisance.scaler.scale(data.outcome)[observed]
    assigned = data.treatment[:, None] == np.asarray(data.arm_codes)
    assert np.all(np.any(assigned[~observed], axis=0))
    w = data.weights
    for row, outcome, treatment, observation in zip(
        record.trace, outcomes, treatments, observations, strict=True
    ):
        q = np.clip(outcome.targeted.observed[observed], 1e-15, 1 - 1e-15)
        q_term = w[observed] @ (y * np.log(q) + (1 - y) * np.log(1 - q))
        g = treatment.propensity
        response = assigned[:, 1:] if arms == 2 else assigned
        g = g.reshape(len(w), -1)
        g_term = w @ np.log(np.where(response, g, 1 - g)).sum(axis=1)
        m = observation.propensity[assigned]
        m_term = w @ np.log(np.where(observed, m, 1 - m))
        assert outcome.loglik == pytest.approx(q_term, rel=1e-12)
        assert treatment.loglik == pytest.approx(g_term, rel=1e-12)
        assert observation.loglik == pytest.approx(m_term, rel=1e-12)
        assert row[-1] == pytest.approx(q_term + g_term + m_term, rel=1e-12)
    np.testing.assert_array_equal(fit.targeted.observed, outcomes[-1].targeted.observed)
    np.testing.assert_array_equal(fit.mechanism.propensity, treatments[-1].propensity)
    np.testing.assert_array_equal(record.observation.propensity, observations[-1].propensity)
    assert fit.loglik == outcomes[-1].loglik
    assert fit.mechanism.loglik == treatments[-1].loglik
    assert record.observation.loglik == observations[-1].loglik


def test_randomized_missing_outcome_fit_refuses_simulated_confounding_before_work(
    randomized_fit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # X82 part F (e): a missing outcome is no longer a fit-wide stop.  A moved treatment
    # still needs the observation declaration, unless an earlier fit-wide stop applies.
    forbid_draw_and_refit(monkeypatch, randomized_fit.estimator)
    fit_wide = _fit_wide_refusal(randomized_fit)
    assert fit_wide != _MISSING_OUTCOME_REFUSAL
    capability = randomized_fit.sensitivity.capability("simulated_confounding")
    if fit_wide is not None:
        assert not capability.available
        assert capability.status is AssessmentStatus.UNAVAILABLE
        assert capability.refusal == fit_wide
    reason = fit_wide or _MISSING_OUTCOME_REFUSAL
    with pytest.raises(CapabilityError) as refusal:
        simulated_confounding(
            randomized_fit,
            grid=ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.2)),
            benchmark_covariates=("W1",),
            random_state=17,
        )
    assert str(refusal.value) == reason.message()


def test_the_reduced_fit_record_names_the_construction_that_ran(randomized_fit) -> None:
    """The other half of ``test_drtmle_fit.py::test_it_records_what_it_fitted``.

    ``result.extra["drtmle"]`` reported ``reduction="univariate"`` for a fit that ran the
    five-regression construction, because it recorded the constructor argument rather than
    the object.  It also recorded only ``g_bounds``, though ``gamma_m`` and the observation
    mechanism are both formed at ``nuisance_bound`` and neither is reachable from the one
    bound it did carry.
    """
    report = randomized_fit.extra["drtmle"]

    assert report.guard == ("Q", "g")
    assert report.reduction == "missing_outcome"
    assert set(report.diagnostics) == {"gamma_a", "gamma_m", "r_a", "r_m", "e"}
    assert report.missingness_bound == randomized_fit.config.missingness_bound


def test_each_arms_covariate_divides_by_separately_targeted_mechanisms(randomized_fit) -> None:
    data = randomized_fit.data
    repeat = randomized_fit.repeats[0]
    fluctuation = repeat.fluctuations["mean"]
    lower, upper = fluctuation.reduction.bounds
    targeted_upper = np.asarray(fluctuation.mechanism.propensity, dtype=float)
    targeted_g = np.column_stack([1.0 - targeted_upper, targeted_upper])
    targeted_m = np.asarray(fluctuation.reduction.observation.propensity, dtype=float)
    current = replace(
        repeat.nuisance,
        propensity=Propensity(targeted_g, data.arm_codes),
        missingness=targeted_m,
    )

    submodel = build_submodel(
        data,
        current,
        "mean",
        bounds=fluctuation.reduction.bounds,
        nuisance_bound=randomized_fit.config.missingness_bound,
    )
    for column, arm in enumerate(data.arm_codes):
        expected = 1.0 / (
            np.clip(targeted_g[:, column], lower, upper)
            * np.clip(targeted_m[:, column], randomized_fit.config.missingness_bound, 1.0)
        )
        np.testing.assert_array_equal(submodel.arms[arm][:, column], expected)
    assert fluctuation.mechanism.propensity.ndim == 1
    assert fluctuation.reduction.observation.propensity.shape == targeted_m.shape


def test_the_five_reductions_and_observation_tilt_survive_serialization(
    randomized_fit, tmp_path
) -> None:
    path = tmp_path / "drtmle-missing.cleverly"
    randomized_fit.save(path)
    restored = load(path)
    before = randomized_fit.repeats[0].fluctuations["mean"].reduction
    after = restored.repeats[0].fluctuations["mean"].reduction
    assert isinstance(after.reduced, MissingOutcomeReducedSet)
    for name in ("gamma_a", "gamma_m", "r_a", "r_m", "e"):
        np.testing.assert_array_equal(getattr(after.reduced, name), getattr(before.reduced, name))
    np.testing.assert_array_equal(after.observation.propensity, before.observation.propensity)
    assert restored.diagnostics.score_equations() == randomized_fit.diagnostics.score_equations()
    # The truncation columns read `nuisance.missingness` and `reduction.missingness_bound`,
    # both of which are persisted -- so a reloaded fit must report the same contract as the
    # fit it came from, rather than one measured on whatever survived the round trip.
    assert restored.diagnostics.corrections().rows == (
        randomized_fit.diagnostics.corrections().rows
    )


def test_the_report_shows_the_product_the_covariate_divides_by(randomized_fit) -> None:
    mechanisms = randomized_fit.diagnostics.support().mechanisms
    joint = randomized_fit.nuisance.propensity.values * randomized_fit.nuisance.missingness
    assert mechanisms["P(A=a,Delta=1|W)"]["min"] == pytest.approx(float(joint.min()))
    assert mechanisms["P(A=a,Delta=1|W)"]["min"] < mechanisms["P(Delta=1|A,W)"]["min"]


def test_treatment_truncation_sweep_counts_only_the_treatment_mechanism(randomized_fit) -> None:
    propensity = randomized_fit.nuisance.propensity.values
    bound = 0.1
    curve = randomized_fit.diagnostics.truncation_curve(bounds=[bound])
    reported = float(np.asarray(curve["truncated_fraction"])[0])
    assert reported == pytest.approx(float(np.mean((propensity < bound) | (propensity > 0.9))))


def test_observation_truncation_sweep_refits_at_and_counts_the_selected_bound(
    randomized_fit,
) -> None:
    missingness = randomized_fit.nuisance.missingness
    assert missingness is not None
    bound = 0.2
    curve = randomized_fit.diagnostics.truncation_curve(bounds=[bound], mechanism=True)
    reported = float(np.asarray(curve["truncated_fraction"])[0])
    assert reported == pytest.approx(float(np.mean(missingness < bound)))

    estimator = randomized_fit.estimator
    assert estimator is not None
    _, fluctuations = estimator.retarget(
        randomized_fit.data,
        randomized_fit.repeats[0].nuisance,
        estimands=("ate",),
        nuisance_bound=bound,
    )
    reduced = fluctuations["mean"].reduction.reduced
    assert isinstance(reduced, MissingOutcomeReducedSet)
    assert reduced.missingness_bound == bound


def test_corrections_keep_the_three_paper_blocks_separate(randomized_fit) -> None:
    repeat = randomized_fit.repeats[0]
    fluctuation = repeat.fluctuations["mean"]
    parts = correction_parts(
        randomized_fit.data,
        repeat.nuisance,
        fluctuation,
        fluctuation.targeted,
        repeat.nuisance.scaler.scale(randomized_fit.data.outcome),
    )
    assert parts.d_a is not None and parts.d_m is not None and parts.d_y is not None
    for arm in randomized_fit.data.arm_codes:
        np.testing.assert_array_equal(parts.d_g[arm], parts.d_a[arm] + parts.d_m[arm])


def test_treatment_correction_has_a_nonzero_independent_witness() -> None:
    reduced = MissingOutcomeReducedSet(
        gamma_a=np.full((4, 2), 0.5),
        gamma_m=np.full((4, 2), 0.7),
        r_a=np.full((4, 2), 0.2),
        r_m=np.full((4, 2), -0.1),
        e=np.array([[0.2, -0.1], [0.3, -0.2], [0.4, -0.3], [0.5, -0.4]]),
        arms=(0.0, 1.0),
        g_bounds=(1e-6, 1 - 1e-6),
        missingness_bound=0.01,
    )
    treatment = np.array([0.0, 0.0, 1.0, 1.0])
    observed = np.array([True, False, True, False])
    targeted = InitialFit(
        np.array([0.2, 0.3, 0.4, 0.5]),
        {0.0: np.zeros(4), 1.0: np.ones(4)},
    )
    parts = missing_outcome_correction_parts(
        np.array([0.1, 0.2, 0.3, 0.4]),
        targeted,
        treatment,
        observed,
        reduced,
        np.array([0.45, 0.55, 0.60, 0.50]),
        np.full((4, 2), 0.7),
        g_bounds=(1e-6, 1 - 1e-6),
        missingness_bound=0.01,
        guard=("Q", "g"),
    )
    assert parts.d_a is not None and parts.d_m is not None
    assert np.max(np.abs(parts.d_a[1.0])) > 0.1
    collapsed = parts.d_a[1.0] + parts.d_m[1.0]
    np.testing.assert_array_equal(parts.d_g[1.0], collapsed)
    assert np.max(np.abs(parts.d_a[1.0] - collapsed)) > 0.01


@ARMS
@pytest.mark.parametrize("guard", [("Q",), ("g",)])
def test_partial_guards_are_refused_for_missing_outcomes(guard, arms: int) -> None:
    with pytest.raises(CapabilityError, match="requires guard"):
        _estimator(guard=guard, estimands=("ate",)).fit(
            _with_arms(_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )


class _FailIfFit(BaseEstimator):
    def fit(self, X, y, sample_weight=None):  # pragma: no cover - failure is the assertion
        raise AssertionError("known randomization probabilities must bypass treatment fitting")

    def predict(self, X):  # pragma: no cover - failure is the assertion
        raise AssertionError("known randomization probabilities must bypass treatment prediction")


def test_known_probabilities_bypass_the_treatment_learner() -> None:
    frame = _trial(n=260, seed=17)
    estimator = DRTMLE(
        randomized=False,
        cross_fit=False,
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=_FailIfFit(),
        missingness_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        reduced_outcome_learner=sklearn.linear_model.LinearRegression(),
        reduced_mechanism_residual_learner=sklearn.linear_model.LinearRegression(),
        reduced_treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    result = estimator.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1", "W2"],
        delta="Delta",
        treatment_probabilities=np.full(len(frame), 0.5),
    ).single()
    np.testing.assert_array_equal(result.nuisance.propensity.values, np.full((len(frame), 2), 0.5))
    assert result.diagnostics.score_equations().passed


def test_two_dimensional_known_probabilities_are_copied() -> None:
    frame = _trial(n=140, seed=29)
    supplied = np.full((len(frame), 2), 0.5)
    result = (
        _estimator()
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=supplied,
        )
        .single()
    )
    before = result.nuisance.propensity.values.copy()
    assert not np.shares_memory(supplied, result.nuisance.propensity.values)
    supplied[:, :] = (0.2, 0.8)
    np.testing.assert_array_equal(result.nuisance.propensity.values, before)


def test_known_probabilities_survive_whole_result_persistence(tmp_path) -> None:
    frame = _trial(n=120, seed=31)
    result = (
        _estimator()
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=np.full(len(frame), 0.5),
        )
        .single()
    )
    path = tmp_path / "known-probabilities.cleverly"
    result.save(path)
    restored = load(path)
    assert restored.diagnostics.score_equations() == result.diagnostics.score_equations()
    curve = restored.diagnostics.truncation_curve(bounds=[0.05])
    assert len(curve) == len(result.estimates)
    refitted = restored.estimator.refit(restored.data)
    np.testing.assert_array_equal(
        refitted.nuisance.propensity.values,
        restored.nuisance.propensity.values,
    )


@ARMS
def test_observational_missing_outcomes_route_to_the_composite(arms: int) -> None:
    """Without ``randomized=`` a guarded fit with ``delta=`` runs the composite construction.

    ``tests/unit/test_composite_missing_data.py`` holds its evidence; this pins the route.
    """
    result = (
        DRTMLE(
            cross_fit=False,
            estimands=("ate",),
            simultaneous=False,
            outcome_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
            missingness_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        )
        .fit(
            _with_arms(_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )
        .single()
    )
    assert result.extra["missing_data"] == "composite"
    assert result.extra["drtmle"].missing_data == "composite"
    assert result.extra["drtmle"].reduction == "univariate"


@ARMS
def test_cross_fitted_missing_outcomes_are_refused(arms: int) -> None:
    """The message names the remedy in the engine and the public spelling.

    ``Y`` is binary here rather than the module's Gaussian ``_trial``, so the package's
    generic cross-fitted-scale refusal (which needs a declared ``q_bounds`` for a
    continuous outcome) stays quiet and this construction-specific refusal is the one
    that fires.
    """
    with pytest.raises(CapabilityError, match="cross-validated extension") as caught:
        DRTMLE(randomized=True, estimands=("ate",)).fit(
            _with_arms(_binary_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )
    assert str(caught.value).endswith(
        "Pass cross_fit=False (CrossFitting(enabled=False) on DRTMLEMethod)."
    )


@ARMS
def test_cross_fitted_missing_outcomes_refuse_before_a_fold_draw(monkeypatch, arms: int) -> None:
    """An unsupported fit does not reach a seed-dependent fold-support check."""

    def forbid_draw(*args: object, **kwargs: object) -> None:
        raise AssertionError("an unsupported fit drew folds")

    monkeypatch.setattr(DRTMLE, "_repeat_draws", forbid_draw)
    learners = never_fit_learners()
    with pytest.raises(CapabilityError, match="does not establish its cross-validated"):
        DRTMLE(
            guard=(),
            randomized=False,
            n_folds=3,
            stratify_folds="none",
            estimands=("ate",) if arms == 3 else ("ate", "ey1", "ey0"),
            **learners,
        ).fit(
            _with_arms(_binary_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )
    assert NeverFit.calls == 0


@ARMS
@pytest.mark.parametrize("stratify_folds", ["treatment", "none"])
@pytest.mark.parametrize("randomized", [True, False])
def test_an_unguarded_cross_fitted_missing_outcome_fit_is_refused(
    randomized: bool, stratify_folds: str, arms: int
) -> None:
    """``guard=()`` is a plain TMLE, and it met none of the guarded refusals.

    The cross-fit refusal now runs at every guard, before any learner fits. Before the
    hoist this fit returned a result (RM9 probe C).

    ``stratify_folds='treatment'`` no longer reaches that refusal at all: the engine
    itself refuses that fold policy under ``cross_fit=True``, at construction, for every
    estimator (the fold and outcome-scale rules). Only ``stratify_folds='none'`` -- the only policy a
    cross-fitted fit may still declare -- reaches the construction-specific refusal below,
    which is why the two policies are no longer asserted to agree. ``Y`` is binary, as in
    :func:`test_cross_fitted_missing_outcomes_are_refused`, so the generic scale refusal
    does not preempt it either.
    """
    learners = never_fit_learners()
    estimands = ("ate",) if arms == 3 else ("ate", "ey1", "ey0")
    if stratify_folds == "treatment":
        with pytest.raises(ValueError, match="stratify_folds='none'"):
            DRTMLE(
                guard=(),
                randomized=randomized,
                n_folds=3,
                stratify_folds=stratify_folds,
                estimands=estimands,
                **learners,
            )
        assert NeverFit.calls == 0
        return

    estimator = DRTMLE(
        guard=(),
        randomized=randomized,
        n_folds=3,
        stratify_folds=stratify_folds,
        estimands=estimands,
        **learners,
    )
    with pytest.raises(CapabilityError, match="does not establish its cross-validated"):
        estimator.fit(
            _with_arms(_binary_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )
    assert NeverFit.calls == 0


@ARMS
def test_bivariate_missing_outcomes_are_refused_as_a_different_construction(arms: int) -> None:
    with pytest.raises(CapabilityError, match="complete-outcome construction"):
        DRTMLE(
            randomized=True,
            cross_fit=False,
            reduction="bivariate",
            estimands=("ate",),
        ).fit(
            _with_arms(_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        )


@pytest.mark.parametrize(
    "probabilities, message",
    [
        (np.full(99, 0.5), "99 rows"),
        (np.full((100, 3), 1 / 3), r"must be \(n,\)"),
        (np.zeros(100), "strictly between"),
        (np.column_stack([np.full(100, 0.5), np.full(100, 0.4)]), "sum to one"),
        ({"nope": np.full(100, 0.5), 1: np.full(100, 0.5)}, "not a level"),
        ({1: np.full(100, 0.6)}, "must name every arm"),
        ({0: np.full(3, 0.4), 1: np.full(100, 0.6)}, r"\[0\] has 3 rows"),
    ],
)
def test_invalid_known_probability_shapes_are_refused(probabilities, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _estimator().fit(
            _trial(100),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=probabilities,
        )


@pytest.mark.parametrize(
    "probabilities, message",
    [
        (
            np.full(100, 0.5),
            r"as an \(n,\) vector is P\(A = 1\.0 \| W\) and describes two arms only; A has 3 "
            r"levels \[0\.0, 1\.0, 2\.0\]\. Pass an \(n, 3\) array",
        ),
        (np.full(99, 0.5), "describes two arms only"),
        (
            np.full((100, 2), 0.5),
            r"must be \(n, 3\) in the level order \[0\.0, 1\.0, 2\.0\], or a mapping keyed "
            r"by those levels; got \(100, 2\)",
        ),
        (np.full((100, 3), 0.4), "sum to one"),
        ({0.0: np.full(100, 0.5), 1.0: np.full(100, 0.5)}, "must name every arm"),
    ],
)
def test_invalid_three_arm_known_probabilities_are_refused(probabilities, message: str) -> None:
    """A vector is refused before it is stacked: it names one arm of three."""
    with pytest.raises(ValueError, match=message):
        _estimator(estimands=("ate",)).fit(
            _with_arms(_trial(100), 3),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=probabilities,
        )


@ARMS
def test_bootstrapping_known_probabilities_reads_each_replicates_rows(arms: int) -> None:
    """The mechanism is carried on the data, so a replicate reads the rows it drew.

    At ``guard=()`` the fit is the ordinary missing-outcome TMLE, whose remainder is a
    product.  The declaration lives on :class:`~cleverly.data.CausalData`, and ``subset``
    indexes it with the rows.  ``_FailIfFit`` is the witness that no replicate fell back to
    the treatment learner: ``run_bootstrap`` keeps a failed replicate as a failure, so
    ``n_failed == 0`` says every replicate divided by the declaration.
    """
    frame = _with_arms(_trial(100), arms)
    result = (
        _estimator(guard=(), n_bootstrap=5, estimands=("ate",), treatment_learner=_FailIfFit())
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=_uniform(100, arms),
        )
        .single()
    )
    assert result.bootstrap is not None
    assert result.bootstrap.n_failed == 0
    assert result.config.treatment_mechanism == "known"


@ARMS
def test_bootstrapping_the_randomized_route_on_declared_data_is_admitted(arms: int) -> None:
    """A guarded fit with ``delta=`` on declared data runs the randomized construction.

    The declaration supplies ``g_A`` only.  With a wrong outcome regression the remainder is
    linear in the observation mechanism's error, and the analytic interval carries that limit
    (``docs/technical-reference/dr-tmle/theorem.md``, "A known treatment mechanism").  A
    full-refit bootstrap resamples the same estimator, so it rests on the same remainder and
    is admitted on the same terms, as it is on the route with an estimated ``g_A``.
    ``_FailIfFit`` is the witness that every replicate divided by the declaration.
    """
    result = (
        _estimator(
            guard=("Q", "g"), n_bootstrap=5, estimands=("ate",), treatment_learner=_FailIfFit()
        )
        .fit(
            _with_arms(_trial(100), arms),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=_uniform(100, arms),
        )
        .single()
    )
    assert result.bootstrap is not None
    assert result.bootstrap.n_failed == 0
    assert result.config.treatment_mechanism == "known"
    assert result.extra["missing_data"] == "randomized_missing_outcome"


def test_known_probabilities_configure_an_unguarded_plain_tmle() -> None:
    """``guard=()`` with ``delta=`` was refused, and the message named ``delta=``.

    It is bit for bit a plain TMLE, and a trial's design probabilities are exactly what
    such a fit should divide by -- so the refusal was both unnecessary and, on a fit that
    *had* passed ``delta=``, false. ``_FailIfFit`` is the witness that the supplied array
    reached the fit rather than the refusal merely being gone: the treatment learner must
    never run, and ``contract == "none"`` is what says the unguarded path was taken.
    """
    frame = _trial(n=260, seed=17)
    estimator = DRTMLE(
        guard=(),
        randomized=False,
        cross_fit=False,
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=_FailIfFit(),
        missingness_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    result = estimator.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1", "W2"],
        delta="Delta",
        treatment_probabilities=np.full(len(frame), 0.5),
    ).single()

    np.testing.assert_array_equal(result.nuisance.propensity.values, np.full((len(frame), 2), 0.5))
    assert result.extra["drtmle"].guard == ()
    capability = result.diagnostics.capability("corrections")
    assert capability.status is AssessmentStatus.NOT_APPLICABLE
    with pytest.raises(CapabilityError, match="subtracts no correction term"):
        result.diagnostics.corrections()
    assert result.diagnostics.score_equations().passed


@ARMS
def test_known_probabilities_without_delta_fit_the_complete_data_dr_tmle(arms: int) -> None:
    """Complete data with a known mechanism is Theorem 1 at ``g_n = g0``, and it fits.

    The refusal that stood here claimed that no complete-data construction reads a known
    mechanism.  Benkeser et al. (2017), Theorem 1, holds at the degenerate estimator
    ``g_n = g0``, so the refusal is lifted.  The treatment learner never runs.
    """
    frame = _trial(n=120, seed=3).assign(Y=lambda f: f["Y"].fillna(0.0)).drop(columns=["Delta"])
    frame = _with_arms(frame, arms)
    result = (
        _estimator(estimands=("ate",), treatment_learner=_FailIfFit())
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities=_uniform(len(frame), arms),
        )
        .single()
    )
    assert result.extra["missing_data"] == "complete"
    assert result.nuisance.treatment_mechanism == "known"


def _labelled_trial(n: int = 300, seed: int = 21) -> tuple[pd.DataFrame, np.ndarray]:
    """A stratified trial whose arms are named, so the positional binding is asymmetric.

    ``active`` sorts before ``placebo``, so arm code ``1`` is ``placebo`` and a caller who
    reads the one-dimensional form as "the probability of treatment" inverts the design.
    The allocation is unequal *and* varies with ``W1``: a constant one would make the
    inversion invisible in the point estimate, because rescaling both arms' clever
    covariates by constants is absorbed by the fluctuation's own coefficients.
    """
    frame = _trial(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    active = np.where(frame["W1"].to_numpy() > 0.0, 0.75, 0.55)
    treated = rng.binomial(1, active).astype(float)
    frame["A"] = treated
    frame["arm"] = np.where(treated == 1.0, "active", "placebo")
    return frame, active


def test_known_probabilities_may_be_keyed_by_the_arm_they_belong_to() -> None:
    """The mapping form says which arm each column is, and matches the positional one.

    ``{"active": p_active, "placebo": p_placebo}`` and the ``(n,)`` vector
    ``P(A = 'placebo' | W)`` are the same design stated two ways, so they must give the
    same mechanism.  Writing the vector as ``P(A = 'active' | W)`` instead is a different
    design, and the assertion at the end is that the two really do differ -- otherwise the
    agreement above would be vacuous.
    """
    frame, active = _labelled_trial()
    keyword = {"outcome": "Y", "treatment": "arm", "covariates": ["W1", "W2"], "delta": "Delta"}
    keyed = (
        _estimator()
        .fit(frame, **keyword, treatment_probabilities={"active": active, "placebo": 1.0 - active})
        .single()
    )
    positional = _estimator().fit(frame, **keyword, treatment_probabilities=1.0 - active).single()
    np.testing.assert_array_equal(
        keyed.nuisance.propensity.values, positional.nuisance.propensity.values
    )
    # Column 1 is `placebo`, the second sorted level -- not "the treated arm".
    np.testing.assert_allclose(keyed.nuisance.propensity.arm(1.0), 1.0 - active)
    inverted = _estimator().fit(frame, **keyword, treatment_probabilities=active).single()
    assert abs(inverted.estimates["ate"].psi - keyed.estimates["ate"].psi) > 1e-8


def test_an_unnamed_probability_vector_says_which_arm_it_bound_to() -> None:
    """The message names the resolved level, since the code is what the caller cannot see."""
    frame, _ = _labelled_trial(n=120)
    with pytest.raises(ValueError, match="P\\(arm = 'placebo' \\| W\\)"):
        _estimator().fit(
            frame,
            outcome="Y",
            treatment="arm",
            covariates=["W1", "W2"],
            delta="Delta",
            treatment_probabilities=np.full((len(frame), 3), 1 / 3),
        )


#: The fit of ``mar-drtmle`` replicate 0, recorded on the unmodified tree before the
#: K-arm change (6a55f038), as ``float.hex``. The committed artifact
#: ``tests/canonical/drtmle_mar/replicates.parquet`` holds these values exactly on the
#: Windows machine that recorded them (gap 0). The tolerance allows the last-ulp
#: differences of another platform's BLAS, libm or solver path.
_PRE_F4_REPLICATE_0 = {
    "ey0": ("0x1.88ecb051dbd27p-2", "0x1.8b54c269b0d42p-6"),
    "ey1": ("0x1.367af956d4375p-1", "0x1.5c36bc5bf2ef8p-6"),
    "ate": ("0x1.c81284b799386p-3", "0x1.07e4b60970f56p-5"),
}


@pytest.mark.usefixtures("without_arm_leverage")
def test_two_arm_missing_drtmle_matches_the_pre_f4_fit() -> None:
    """At two arms the shipped binary route runs unchanged: one shared tilt of ``g_1``.

    Two pins. The literal pin compares the registered study's replicate 0 with its pre-F4
    values, which predate the arm leverage correction (X151-F5), so the fit runs without it. The structural pin checks the route: the targeted treatment mechanism is the
    ``(n,)`` upper-arm vector of one two-parameter tilt, where the armwise route would
    return ``(n, 2)``.
    """
    from tests.studies import canonical_mar_drtmle as study

    frame, _ = study.draw_scenario(study.SCENARIO, study.PRIMARY_N, 0)
    result = study.fit_cleverly(frame)
    for name, (psi, std_error) in _PRE_F4_REPLICATE_0.items():
        estimate = result[name]
        assert estimate.psi == pytest.approx(float.fromhex(psi), rel=1e-12, abs=0.0)
        assert estimate.std_error == pytest.approx(float.fromhex(std_error), rel=1e-12, abs=0.0)
    mechanism = result.repeats[0].fluctuations["mean"].mechanism
    assert np.asarray(mechanism.propensity).shape == (result.data.n,)
    assert np.asarray(mechanism.score).shape == (2,)


class TestTheContractSeesTheObservationTruncations:
    """Which estimator a missing-outcome fit's numbers are evidence about.

    ``correction_check`` measured the contract on the **treatment** mechanism alone --
    ``reported_mechanism`` returns the targeted treatment propensity by its own docstring,
    and ``initial_clipped`` counted ``propensity.values`` -- while
    ``nuisance.missingness`` and ``reduction.observation`` were both in scope. That is
    blind in exactly the regime this construction is for: a randomized trial's treatment
    mechanism is flat by design and *cannot* clip, so the three columns that existed all
    read "inactive" however much of ``P(Delta=1|A,W)`` was pinned at ``nuisance_bound``,
    and the fit was certified ``"theorem"``.

    **The pair of fits is the test**, as it is for the complete-data label in
    ``test_drtmle_fit.py``: a column that could not disagree is not a witness.
    """

    def test_a_well_behaved_trial_is_still_the_theorems_estimator(self, randomized_fit) -> None:
        check = randomized_fit.diagnostics.corrections()

        assert check.contract == "theorem"
        assert check.truncations_active == ()
        assert check.observation_clip_share == 0.0
        assert check.observation_margin > MARGIN_ACTIVE

    def test_an_in_sample_theorem_fit_is_called_the_theorems_estimator(
        self, randomized_fit
    ) -> None:
        """The witness for the cross-fitted sentence in ``test_drtmle_fit.py``.

        This fit has one fold, so Theorem 1's construction is the theorem's estimator.
        """
        assert randomized_fit.nuisance.folds.n_folds == 1
        summary = randomized_fit.diagnostics.corrections().summary()

        assert summary.note("theorem_in_sample").text == vocabulary.NOTE_TEXTS["theorem_in_sample"]
        assert "theorem_cross_fitted" not in summary.note_codes
        assert summary.facts[vocabulary.PREDICTIONS] == "in-sample"

    def test_a_pinched_observation_mechanism_is_bound_active(self, pinched_observation_fit) -> None:
        """The nonzero witness. Both observation truncations bite, and the label says so."""
        check = pinched_observation_fit.diagnostics.corrections()

        assert check.observation_clip_share > 0.05
        assert check.observation_margin <= MARGIN_ACTIVE
        assert check.contract == "bound-active"
        assert check.truncations_active == (
            "pi-hat at the initial fit",
            "pi* at the exit",
        )

    def test_every_column_that_existed_before_calls_this_fit_the_theorems(
        self, pinched_observation_fit
    ) -> None:
        """The deliberate-mutation control, written down rather than promised.

        Every truncation column ``correction_check`` carried before this pair is inactive
        on this fixture -- the treatment mechanism at both ends, and the gamma reductions
        the ``gr1_margin`` column reuses. So a check reading only them returns
        ``"theorem"`` here, which is what it did. Reverting the fix therefore *must* turn
        the assertions above red, and this test is also what forbids the fixture from
        drifting into a state where some other truncation is doing the work.
        """
        check = pinched_observation_fit.diagnostics.corrections()

        assert check.initial_clip_share == 0.0
        assert check.margin > MARGIN_ACTIVE
        assert check.gr1_margin > MARGIN_ACTIVE

    def test_bound_active_is_a_scope_label_here_too(self, pinched_observation_fit) -> None:
        """A pinched fit is outside Theorem 1, not broken -- as on the complete-data path."""
        check = pinched_observation_fit.diagnostics.corrections()

        assert check.passed
        assert check.identity_failures() == ()
        assert check.correction_failures() == ()
        assert pinched_observation_fit.diagnostics.score_equations().passed

    def test_the_two_new_columns_are_on_the_face_of_the_check(
        self, pinched_observation_fit
    ) -> None:
        check = pinched_observation_fit.diagnostics.corrections()
        frame = check.to_frame()
        summary = check.summary()

        assert {"observation_clipped", "observation_margin"} <= set(frame.columns)
        assert all(row.observation_clipped > 0 for row in check.rows)
        assert "the recording model at the end" in summary.note("cap_active").text
        assert "the initial recording model" in summary.note("cap_active").text
        assert "theorem_in_sample" not in summary.note_codes


class TestTheJointRowCountsTheTruncationTheEstimatorApplies:
    """``P(A=a,Delta=1|W)`` is a derived denominator, and it has no bound of its own.

    The row counted its ``clipped`` cells against ``g_bounds[0] * nuisance_bound`` -- a
    floor that appears nowhere else in the package, because the estimator truncates the
    two factors **separately** and multiplies them. A raw product only falls below the
    product of the floors when *both* factors are small, so the count was a strict subset
    of the cells truncation altered, and at the shipped defaults the floor is small enough
    that the row reported essentially zero however hard the observation bound was working.
    """

    def test_it_counts_the_cells_either_factors_truncation_altered(
        self, pinched_observation_fit
    ) -> None:
        treatment = pinched_observation_fit.nuisance.propensity.values
        observation = pinched_observation_fit.nuisance.missingness
        g_lower, g_upper = pinched_observation_fit.config.g_bounds
        m_lower = pinched_observation_fit.config.missingness_bound
        altered = (treatment < g_lower) | (treatment > g_upper) | (observation < m_lower)
        stats = pinched_observation_fit.diagnostics.support().mechanisms["P(A=a,Delta=1|W)"]

        assert altered.sum() > 0, "the fixture's precondition: the truncation must bite"
        assert stats["clipped"] == pytest.approx(float(altered.sum()))
        assert stats["clipped_fraction"] == pytest.approx(float(altered.mean()))

        # The control. The product floor this row used to count against is applied by no
        # code, and counts strictly fewer cells -- so the assertions above are red the
        # moment it comes back.
        product_floor = float(((treatment * observation) < g_lower * m_lower).sum())
        assert product_floor < stats["clipped"]

    def test_its_effective_sample_size_uses_the_denominator_the_equation_forms(
        self, pinched_observation_fit
    ) -> None:
        """``clip(g) * clip(pi)``, not ``max(g * pi, g_lo * m_lo)``, which nothing forms."""
        data = pinched_observation_fit.data
        treatment = pinched_observation_fit.nuisance.propensity.values
        observation = pinched_observation_fit.nuisance.missingness
        g_lower, g_upper = pinched_observation_fit.config.g_bounds
        m_lower = pinched_observation_fit.config.missingness_bound
        bounded = np.clip(treatment, g_lower, g_upper) * np.clip(observation, m_lower, 1.0)
        treated = data.treatment == 1.0
        # Rows with no recorded outcome contribute an exact zero to the residual term, so
        # the mechanism never weights them and they do not belong in its ESS.
        contributing = np.asarray(data.observed, dtype=bool)
        used = np.where(treated, bounded[:, 1], bounded[:, 0])[contributing]

        weights = 1.0 / used
        expected = (weights.sum() ** 2 / np.square(weights).sum()) / float(used.size)
        stats = pinched_observation_fit.diagnostics.support().mechanisms["P(A=a,Delta=1|W)"]

        assert stats["ess_ratio"] == pytest.approx(expected)

        # The control, as above: the floored raw product is a third array, neither the one
        # that was fitted nor the one that was divided by.
        raw = treatment * observation
        floored = np.maximum(
            np.where(treated, raw[:, 1], raw[:, 0])[contributing], g_lower * m_lower
        )
        old_weights = 1.0 / floored
        old = (old_weights.sum() ** 2 / np.square(old_weights).sum()) / float(floored.size)
        assert stats["ess_ratio"] != pytest.approx(old)

    def test_its_concentration_uses_the_same_composed_weights(
        self, pinched_observation_fit
    ) -> None:
        result = pinched_observation_fit
        data = result.data
        g = result.nuisance.propensity.values
        pi = result.nuisance.missingness
        g_lower, g_upper = result.config.g_bounds
        bounded = result.nuisance.propensity.truncate((g_lower, g_upper)).values * np.clip(
            pi, result.config.missingness_bound, 1.0
        )
        selected = np.where(data.treatment == 1.0, bounded[:, 1], bounded[:, 0])[data.observed]
        weights = data.weights[data.observed] / selected
        stats = result.diagnostics.support().mechanisms["P(A=a,Delta=1|W)"]
        for fraction, key in ((0.01, "top_1pct"), (0.05, "top_5pct")):
            count = max(1, int(np.ceil(fraction * weights.size)))
            expected = np.sort(weights)[-count:].sum() / weights.sum()
            assert stats[key] == pytest.approx(expected)

        # The controls.  Concentration is scale-free, so a row that quietly dropped one
        # factor would still report a plausible share; these fail unless both factors are
        # in the denominator the shares were taken over.
        for wrong in (g, pi):
            wrong_at_arm = np.where(data.treatment == 1.0, wrong[:, 1], wrong[:, 0])
            wrong_weights = data.weights[data.observed] / wrong_at_arm[data.observed]
            count = max(1, int(np.ceil(0.05 * wrong_weights.size)))
            share = np.sort(wrong_weights)[-count:].sum() / wrong_weights.sum()
            assert stats["top_5pct"] != pytest.approx(share, abs=1e-4)

    def test_it_names_both_bounds_it_was_truncated_at(self, pinched_observation_fit) -> None:
        """Every other row has one bound; quoting it here named one the row never met."""
        report = pinched_observation_fit.diagnostics.support()
        details = report.summary("full").section(vocabulary.SECTION_DETAILS).lines
        lower, upper = report.bounds
        assert (
            "The joint probability of the treatment and a recorded outcome is capped at "
            f"[{lower:.3f}, {upper:.3f}] x [{report.nuisance_bound:.3f}, 1.000], factor by factor."
        ) in details


def _missing_treatment_frame(column: str, arms: int = 2) -> pd.DataFrame:
    """A complete 100-row frame with a ``arms``-level treatment stored as ``column``."""
    rng = np.random.default_rng(29)
    w1 = rng.normal(size=100)
    a = rng.integers(0, arms, size=100) if arms > 2 else rng.binomial(1, 0.5, size=100)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.2 + 0.8 * a + 0.4 * w1)))).astype(float)
    treatment: np.ndarray = (
        a.astype(float) if column == "float" else np.array(["c", "t", "u"], dtype=object)[a]
    )
    return pd.DataFrame({"W1": w1, "A": treatment, "Y": y})


_MISSING_TREATMENT_CASES = [
    pytest.param("float", np.nan, "no treatment observation indicator", id="numeric"),
    pytest.param("object", None, "contains missing values and is not numeric", id="labels"),
]


def _missing_treatment_fit(frame: pd.DataFrame, **roles: str) -> None:
    NeverFit.calls = 0
    DRTMLE(
        cross_fit=False,
        estimands=("ate",),
        simultaneous=False,
        **never_fit_learners(),
        reduced_outcome_learner=NeverFit(),
        reduced_mechanism_residual_learner=NeverFit(),
        reduced_treatment_learner=NeverFit(),
    ).fit(frame, outcome="Y", treatment="A", covariates=["W1"], **roles)


@ARMS
@pytest.mark.parametrize(("column", "missing", "match"), _MISSING_TREATMENT_CASES)
def test_a_missing_treatment_value_is_refused_before_any_learner(
    column: str, missing: object, match: str, arms: int
) -> None:
    """Without ``treatment_delta=`` the data container refuses a missing treatment.

    A numeric column meets the declaration's message; a label column meets the null-label
    check first, which names the column and the remedy.
    """
    frame = _missing_treatment_frame(column, arms)
    frame.loc[3, "A"] = missing
    with pytest.raises(DataError, match=match):
        _missing_treatment_fit(frame)
    assert NeverFit.calls == 0


@ARMS
@pytest.mark.parametrize(("column", "missing", "match"), _MISSING_TREATMENT_CASES)
def test_a_declared_missing_treatment_is_admitted(
    column: str, missing: object, match: str, arms: int
) -> None:
    """The twin: with ``treatment_delta=`` the same frame reaches a learner fit."""
    del match
    frame = _missing_treatment_frame(column, arms)
    frame.loc[3, "A"] = missing
    frame["DeltaA"] = 1.0
    frame.loc[3, "DeltaA"] = 0.0
    with pytest.raises(AssertionError, match="before any learner is fitted"):
        _missing_treatment_fit(frame, treatment_delta="DeltaA")
    assert NeverFit.calls > 0


@ARMS
@pytest.mark.parametrize(("column", "missing", "match"), _MISSING_TREATMENT_CASES)
def test_a_complete_treatment_reaches_the_learners(
    column: str, missing: object, match: str, arms: int
) -> None:
    """The control: the same frame without the missing value reaches a learner fit."""
    frame = _missing_treatment_frame(column, arms)
    with pytest.raises(AssertionError, match="before any learner is fitted"):
        _missing_treatment_fit(frame)
    assert NeverFit.calls > 0
