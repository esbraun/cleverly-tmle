"""The truth harness of ``learned-regimen-ltmle-three-node``, checked without a study run.

The harness is the study's instrument: rule L4 (a scikit-learn refit of each fold's Q-learning
must give the fit's stored rule sequences on every row), the integrated value of each fold's
sequence, and the exactness gate (the variance rebuilt from the stored node steps). Each check
here has a deliberate mutation that the harness must catch, because a check that passes at the
truth can be blind to a wrong component.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from tests.studies import _learned_regimen_k3_law as law

pytestmark = pytest.mark.xdist_group("learned_regimen_three_node_harness")

N = law.DECLARED_N
SAMPLE_SEED = 912_001
FOLD_SEED = 912_002


@pytest.fixture(scope="module")
def frame():
    return law.draw(N, SAMPLE_SEED)


@pytest.fixture(scope="module")
def declared(frame):
    return law.measured(frame, "declared", FOLD_SEED)


@pytest.fixture(scope="module")
def mutated(frame):
    return law.measured(frame, "declared", FOLD_SEED, mutation=True)


def _monte_carlo(rules: law.Rules, draws: int = 4_000_000, seed: int = 5) -> tuple[float, float]:
    """The value of a rule sequence by Monte Carlo of the intervened law, independent of the
    integrator: the mean of ``Qbar0`` over histories drawn under the rules. Returns the mean and
    its SE."""
    h = law.draw_following(rules, draws, seed)
    q = law.qbar0(h["A1"], h["A2"], h["A3"], h["W1"], h["W2"], h["L2"], h["L3"])
    return float(np.mean(q)), float(np.std(q) / np.sqrt(draws))


def test_the_integrated_optimal_value_matches_monte_carlo() -> None:
    """A check of the law's coding, not of the integrator's accuracy (plan section 5)."""
    value, se = _monte_carlo(law.OPTIMAL)
    assert law.optimal_value().value == pytest.approx(value, abs=4 * se)


@pytest.mark.parametrize("arms", [(0, 0, 0), (1, 1, 1), (1, 0, 1)])
def test_each_static_value_is_exact_enumeration(arms: tuple[int, int, int]) -> None:
    """At a rule sequence that does not read ``W1``, the integrand is smooth in ``W1``: against a
    direct sum over ``(W2, L2, L3)`` with adaptive quadrature over ``W1``."""
    a1, a2, a3 = arms

    def integrand(w1: float, w2: float) -> float:
        total = 0.0
        for l2 in (0.0, 1.0):
            p2 = float(law.l2_prob(a1, w1, w2))
            for l3 in (0.0, 1.0):
                p3 = float(law.l3_prob(a1, a2, w1, l2))
                weight = (p2 if l2 else 1.0 - p2) * (p3 if l3 else 1.0 - p3)
                total += weight * float(law.qbar0(a1, a2, a3, w1, w2, l2, l3))
        return total

    exact = sum(
        0.25 * quad(integrand, -1.0, 1.0, args=(w2,), epsabs=1e-12, epsrel=1e-12)[0]
        for w2 in (0.0, 1.0)
    )
    assert law.static_values()[arms] == pytest.approx(exact, abs=1e-10)


def _quad_value(rules: law.Rules) -> float:
    total = 0.0
    for w2 in law.W2_LEVELS:
        cuts = law.breakpoints(rules, w2)

        def integrand(w1: float, w2: float = w2) -> float:
            return float(law._cell_terms(rules, np.array([w1]), w2)["q1"][0])

        points = [float(c) for c in cuts if -1.0 < c < 1.0]
        total += (
            0.25
            * quad(
                integrand, -1.0, 1.0, points=points or None, limit=400, epsabs=1e-11, epsrel=1e-11
            )[0]
        )
    return total


def test_the_integrator_matches_quad_at_the_optimal_rules() -> None:
    """At a rule sequence that reads ``W1``: adaptive quadrature with the integrator's own
    breakpoints passed, to 1e-8."""
    assert law.optimal_value().value == pytest.approx(_quad_value(law.OPTIMAL), abs=1e-8)


def test_the_integrator_matches_quad_at_a_fitted_fold_sequence(frame) -> None:
    """The second ``W1``-reading triple of plan section 5: one fold's fitted sequence, whose
    rules are polynomial and logistic boundaries rather than the law's own."""
    train = np.arange(len(frame)) % law.N_FOLDS != 0
    rules = law.fitted_rules(law.q_learning(frame, train, "declared").models, "fold")
    assert law.rule_value(rules).value == pytest.approx(_quad_value(rules), abs=1e-8)


def test_the_harness_checks_every_row(declared) -> None:
    assert declared.truth.rows_checked == N
    assert len(declared.truth.fold_values) == law.N_FOLDS
    assert declared.solver_warnings == 0
    # The fold values lie at or below the optimal value, up to the integration error.
    assert max(declared.truth.fold_values) <= law.optimal_value().value + 1e-8
    assert abs(declared.truth.truth - law.optimal_value().value) < 0.05
    se = float(declared.estimate.std_error)
    assert 0.6 < declared.truth.oracle_se / se < 1.4


def test_rule_l4_catches_a_wrong_learner(declared, frame) -> None:
    """The deliberate mutation of rule L4: refitting with another learner of nodes 1 and 2 gives
    other rules on some rows, and the harness refuses the fit."""
    with pytest.raises(law.HarnessMismatch, match="refit rules differ"):
        law.harness(declared.result, frame, "squared_w1")


def test_the_exactness_gate_matches_and_catches_a_moved_variance(
    declared, frame, monkeypatch: pytest.MonkeyPatch
) -> None:
    rebuilt = law.curve_variance(declared.result)
    estimate = declared.estimate
    assert rebuilt == pytest.approx(float(estimate.curve_std_error) ** 2, rel=1e-10)
    assert estimate.folds is not None
    assert float(estimate.std_error) ** 2 == pytest.approx(
        rebuilt + max(0.0, estimate.folds.covariance), rel=1e-10
    )
    original = law.curve_variance
    monkeypatch.setattr(law, "curve_variance", lambda result: original(result) * (1 + 1e-6))
    with pytest.raises(law.HarnessMismatch, match="rebuilt variance"):
        law.harness(declared.result, frame, "declared")


def test_the_validation_row_control_learns_other_rules(declared, mutated, frame) -> None:
    """The ``fold_locality`` control: on one sample and fold seed, rules learned on each fold's
    validation rows differ from the fold-local ones, the harness reproduces them under
    ``mutation=True`` and refuses them without it, and the control reads optimistic."""
    local = np.asarray(declared.result.learned_regimen.fold_rules)
    learned_on_validation = np.asarray(mutated.result.learned_regimen.fold_rules)
    assert np.any(local != learned_on_validation)
    assert mutated.truth.rows_checked == N
    with pytest.raises(law.HarnessMismatch):
        law.harness(mutated.result, frame, "declared")
    optimism = float(mutated.estimate.psi) - mutated.truth.truth
    # The validation-row control deliberately leaks the outcomes. Keep its
    # original displacement in units of the curve SE and check both parts.
    estimate = mutated.estimate
    assert optimism > 2 * float(estimate.curve_std_error)
    assert estimate.folds is not None
    assert float(estimate.std_error) ** 2 == pytest.approx(
        law.curve_variance(mutated.result) + max(0.0, estimate.folds.covariance), rel=1e-10
    )
    assert optimism > 2 * float(mutated.estimate.std_error)


def test_the_untargeted_plug_in_is_the_initial_mean(declared) -> None:
    (regimen_fit,) = declared.result.fits.values()
    initial = np.mean(np.asarray(regimen_fit.steps[0].initial, dtype=float))
    scaler = declared.result.scaler
    expected = scaler.lower + (scaler.upper - scaler.lower) * initial
    assert law.untargeted_estimate(declared.result) == pytest.approx(expected, rel=1e-12)
    assert law.untargeted_estimate(declared.result) != pytest.approx(
        float(declared.estimate.psi), abs=1e-6
    )


def test_the_fit_keys_the_learned_regimen_at_three_nodes(declared) -> None:
    key = declared.result.config.support_key
    assert "learned" in key.family
    assert key.splitting == ("cross_fitted",)
    assert key.missing == ("censoring",)


def test_the_harness_reproduces_the_misspecified_learner(frame) -> None:
    fitted = law.measured(frame, "squared_w1", FOLD_SEED)
    assert fitted.truth.rows_checked == N
    with pytest.raises(law.HarnessMismatch):
        law.harness(fitted.result, frame, "declared")


def test_mean_logistic_recovers_the_law_at_node_3() -> None:
    """The limit's node-3 learner: fitted to the outcome's exact mean on any sample, it returns
    the law's own stratum coefficients."""
    frame = law.draw(20_000, 7)
    rows = (frame["C3"] == 1).to_numpy() & (frame["A1"] == 1).to_numpy()
    rows &= (frame["A2"] == 0).to_numpy() & (frame["A3"] == 1).to_numpy()
    x = frame.loc[rows, ["W1", "W2", "L2", "L3"]].to_numpy(dtype=float)
    mean = law.qbar0(1, 0, 1, *x.T)
    model = law.MeanLogistic().fit(x, mean)
    intercept = law.Y_MAIN[0] + law.Y_BLIP3[0] + law.Y_BLIP3[4] + law.Y_BLIP1[0]
    slopes = (
        law.Y_MAIN[1] + law.Y_BLIP3[2] + law.Y_BLIP1[1],
        law.Y_MAIN[2] + law.Y_BLIP1[2],
        law.Y_MAIN[3],
        law.Y_MAIN[4] + law.Y_BLIP3[1],
    )
    assert model.model.intercept_[0] == pytest.approx(intercept, abs=1e-5)
    assert model.model.coef_[0] == pytest.approx(slopes, abs=1e-5)
