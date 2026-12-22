"""Regimes end to end through the estimator.

The claim that matters most is :meth:`TestAStaticFitIsTheArmFit.test_the_estimates_are
_identical`: with static regimes the regime path must reproduce the arm path *bit for
bit*, not merely to a tolerance. Everything the package says about the arm-indexed
estimands -- their oracle checks, their coverage studies, their fixtures -- then carries
over to the regime path unchanged, and only for as long as that equality holds.
"""

from __future__ import annotations

import numpy as np
import pytest

from cleverly import load
from cleverly.datasets import make_linear_ate
from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import DataError
from cleverly.interventions import Rule, Static, Stochastic
from tests.conftest import FAST_KWARGS, IN_SAMPLE


def _positive_w1(w):
    return (np.asarray(w["W1"]) > 0).astype(int)


@pytest.fixture(scope="module")
def frame():
    return make_linear_ate(n=400, seed=7)[0]


def fit(frame, **overrides):
    """Fit in sample: this module is about the regime machinery, not cross-fitting.

    ``make_linear_ate`` draws a Gaussian outcome, so a cross-fitted fit would need a
    declared ``q_bounds`` it has no reason to state.
    """
    return (
        TMLE(**{**FAST_KWARGS, **IN_SAMPLE, **overrides})
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


class TestAStaticFitIsTheArmFit:
    """The regression surface: a static regime must preserve the binary arm path."""

    @pytest.fixture(scope="class")
    def pair(self, frame):
        # A regime's curve reads the fitted mechanism, so the arm fit does too (X151-F18).
        arms = fit(frame, estimands=("ey0", "ey1", "ate"), calibrate_propensity=False)
        regimes = fit(frame, interventions=(Static(0), Static(1)))
        return arms, regimes

    def test_the_estimates_are_identical(self, pair) -> None:
        arms, regimes = pair
        for arm_name, regime_name in (
            ("ey0", "ey_regime[always 0]"),
            ("ey1", "ey_regime[always 1]"),
            ("ate", "ate_regime[always 1 vs always 0]"),
        ):
            assert regimes.estimates[regime_name].psi == arms.estimates[arm_name].psi
            assert np.array_equal(
                regimes.estimates[regime_name].influence_curve,
                arms.estimates[arm_name].influence_curve,
            )

    def test_the_clever_covariate_is_the_same_arithmetic(self, pair) -> None:
        """Not merely the same estimate: the same columns went into the fluctuation."""
        arms, regimes = pair
        mean = arms.fluctuations["mean"]
        regime = regimes.fluctuations["regime"]
        np.testing.assert_array_equal(np.sort(regime.epsilon), np.sort(mean.epsilon))

    def test_bare_levels_are_read_as_static_regimes(self, frame) -> None:
        explicit = fit(frame, interventions=(Static(0), Static(1)))
        bare = fit(frame, interventions=(0, 1))
        assert bare.estimates.keys() == explicit.estimates.keys()
        assert bare["ey_regime[always 1]"].psi == explicit["ey_regime[always 1]"].psi


class TestARuleIsEstimated:
    @pytest.fixture(scope="class")
    def result(self, frame):
        return fit(
            frame,
            interventions=(
                Static(0, name="never"),
                Rule(
                    lambda w: (np.asarray(w["W1"]) > 0).astype(int),
                    name="treat if W1 > 0",
                    rule_kind="known",
                ),
            ),
        )

    def test_it_reports_a_mean_per_regime_and_one_contrast(self, result) -> None:
        assert list(result.estimates) == [
            "ey_regime[never]",
            "ey_regime[treat if W1 > 0]",
            "ate_regime[treat if W1 > 0 vs never]",
        ]

    def test_two_regimes_keep_their_labels(self, result) -> None:
        """A two-arm fit collapses to ``ate``; two *regimes* must not.

        ``ate`` is kept short because it is historical and unambiguous. "The average
        effect" of one regime against another is neither.
        """
        assert "ate" not in result.estimates

    def test_targeting_solved_the_score_equation(self, result) -> None:
        assert result.diagnostics.score_equations().passed

    def test_the_contrast_is_the_difference_of_the_means(self, result) -> None:
        difference = result["ey_regime[treat if W1 > 0]"].psi - result["ey_regime[never]"].psi
        assert result["ate_regime[treat if W1 > 0 vs never]"].psi == pytest.approx(
            difference, abs=1e-12
        )

    def test_a_rule_that_ignores_W_equals_the_static_fit(self, frame) -> None:
        constant = fit(
            frame,
            interventions=(
                Static(0, name="never"),
                Rule(lambda w: np.ones(len(w), dtype=int), name="everyone", rule_kind="known"),
            ),
        )
        static = fit(frame, interventions=(Static(0, name="never"), Static(1, name="everyone")))
        assert constant["ey_regime[everyone]"].psi == static["ey_regime[everyone]"].psi

    def test_the_reference_regime_can_be_chosen(self, frame) -> None:
        flipped = fit(
            frame,
            reference="treat if W1 > 0",
            interventions=(
                Static(0, name="never"),
                Rule(
                    lambda w: (np.asarray(w["W1"]) > 0).astype(int),
                    name="treat if W1 > 0",
                    rule_kind="known",
                ),
            ),
        )
        assert "ate_regime[never vs treat if W1 > 0]" in flipped.estimates


class TestAStochasticRegime:
    def test_a_coin_flip_regime_lands_midway_between_the_arms(self, frame) -> None:
        r"""``g* = (1/2, 1/2)`` means :math:`\Psi = \tfrac12 E[Y^1] + \tfrac12 E[Y^0]`.

        Not an exact identity in finite samples: the two fits solve different score
        equations, so their targeted predictions differ by the fluctuation. The
        comparison is therefore against the arm fit's midpoint within a standard error --
        which is enough to catch a regime that fell back to one column, since the two
        arms here are far more than an SE apart.
        """
        arms = fit(frame, estimands=("ey0", "ey1"))
        coin = fit(
            frame,
            interventions=(
                Stochastic(
                    lambda w: np.column_stack([np.full(len(w), 0.5)] * 2),
                    "coin",
                    density_kind="known",
                ),
            ),
        )
        midpoint = 0.5 * (arms["ey1"].psi + arms["ey0"].psi)
        estimate = coin["ey_regime[coin]"]
        assert estimate.psi == pytest.approx(midpoint, abs=estimate.std_error)
        assert abs(arms["ey1"].psi - arms["ey0"].psi) > 4 * estimate.std_error

    def test_it_is_refused_when_the_density_is_not_normalised(self, frame) -> None:
        with pytest.raises(DataError, match="rows summing to"):
            fit(
                frame,
                interventions=(
                    Stochastic(
                        lambda w: np.column_stack([np.full(len(w), 0.5)] * 2) * 3,
                        "bad",
                        density_kind="known",
                    ),
                ),
            )


class TestWhatIsRefused:
    def test_an_arm_estimand_cannot_be_asked_of_a_regime_fit(self, frame) -> None:
        with pytest.raises(ValueError, match="do not belong to a fit"):
            fit(frame, estimands=("ey1",), interventions=(Static(0), Static(1)))

    def test_a_regime_estimand_cannot_be_asked_without_interventions(self, frame) -> None:
        with pytest.raises(ValueError, match="do not belong to a fit"):
            fit(frame, estimands=("ey_regime",))

    def test_an_unknown_reference_regime_is_refused(self, frame) -> None:
        with pytest.raises(DataError, match="is not one of the regimes"):
            fit(frame, reference="nowhere", interventions=(Static(0), Static(1)))


class TestTheRegimesTravelWithTheFit:
    @pytest.fixture(scope="class")
    def result(self, frame):
        return fit(
            frame,
            interventions=(
                Static(0, name="never"),
                Rule(_positive_w1, name="rule", rule_kind="known"),
            ),
        )

    def test_support_is_reported_per_regime(self, result) -> None:
        report = result.diagnostics.support()
        assert set(report.regimes) == {"never", "rule"}
        assert report.regimes["rule"].min_support_propensity > 0.0
        assert "rule" in report.summary()

    def test_the_rows_no_regime_loads_are_counted(self, result, frame) -> None:
        """``zero_load``, on the one point-treatment covariate that has exact zeros.

        The regime covariate is ``g*(A | W) / (g(A | W) pi q)``, so a unit whose observed
        arm no declared regime would assign carries an exact zero. Here that is a treated
        unit with ``W1 <= 0``: ``never`` assigns control to everybody and ``rule`` assigns
        treatment only above zero. The count is what separates a group loading part of
        what it targets from one loading all of it unevenly, and the Kish ratio on its own
        cannot tell those two apart.

        ``positivity_report`` is called directly because ``diagnostics.support()`` sends a
        regime fit to :class:`~cleverly.interventions.support.SupportReport` instead.
        """
        from cleverly.sensitivity import positivity_report

        report = positivity_report(result)
        assert set(report.group_score_load) == {"regime"}
        row = report.group_score_load["regime"]
        artifact = result.fluctuations["regime"].absolute_score_weights
        assert artifact is not None
        effective = np.square(artifact.sum(axis=0)) / np.square(artifact).sum(axis=0)
        ratios = effective / artifact.shape[0]
        selected = int(np.argmin(ratios))
        assert row["equation"] == result.fluctuations["regime"].names[selected]
        assert row["zero_load"] == float(np.count_nonzero(artifact[:, selected] == 0.0))
        # Structural zeros remain in the score mask's denominator.
        assert row["n_targeted"] == float(artifact.shape[0]) == float(result.data.n)

    def test_support_dispatches_to_arm_overlap_on_an_arm_fit(self, frame) -> None:
        report = fit(frame).diagnostics.support()
        assert report.n == len(frame)
        assert report.propensity_quantiles

    def test_a_truncation_sweep_retargets_the_same_regimes(self, result) -> None:
        curve = result.diagnostics.truncation_curve([0.01, 0.05])
        names = {str(value) for value in curve["estimand"]}
        assert names == set(result.estimates)

    def test_a_round_trip_preserves_every_number(self, result, tmp_path) -> None:
        path = tmp_path / "regime.joblib"
        result.save(path)
        loaded = load(path)
        for name, estimate in result.estimates.items():
            assert loaded.estimates[name].psi == estimate.psi
            assert np.array_equal(loaded.estimates[name].influence_curve, estimate.influence_curve)
        # The evaluated densities travel, so everything reached through retarget still
        # targets the regimes the fit declared, with the importable rule retained.
        assert loaded.nuisance.regimes is not None
        np.testing.assert_array_equal(
            loaded.nuisance.regimes.values, result.nuisance.regimes.values
        )
        assert loaded.diagnostics.support().regimes.keys() == {"never", "rule"}

    def test_an_importable_rule_survives_whole_result_persistence(self, result) -> None:
        restored = loads(dumps(result))
        assert type(restored.estimator.interventions[1]).__name__ == "Rule"
        assert restored.replayability.refit_nuisances

    def test_static_regimes_can_be_rebuilt(self, frame) -> None:
        result = fit(frame, interventions=(Static(0), Static(1)))
        restored = loads(dumps(result))
        assert [item.level for item in restored.estimator.interventions] == [0, 1]
