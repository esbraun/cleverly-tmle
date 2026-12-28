"""One set of nuisance fits for both controlled direct effects.

The CDE at ``z = 0`` and at ``z = 1`` are different parameters and get one result
each, but they are estimated from *identical* nuisance models: the propensity, the
missingness mechanism, the intermediate mechanism and the outcome regression are all
level-independent -- the outcome model's design uses the observed ``Z`` -- and the
levels differ only in which counterfactual design the outcome regression is predicted
onto.  Fitting per level therefore refits all four models to obtain two extra
prediction vectors.

The test that matters is :meth:`TestIdentical.test_the_shared_path_changes_no_number`:
the optimisation is only worth having if it is invisible in the output.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import sklearn.linear_model
from scipy.special import expit

from cleverly.datasets import GENERATORS, cde_dgp
from cleverly.estimators import TMLE

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

#: A bounded restatement of ``GENERATORS["cde"]``: same propensity, same intermediate
#: mechanism, and the same outcome-mean formula mapped through ``expit`` so the outcome
#: lies in the open interval (0, 1) instead of on the whole line. A cross-fitted fit of
#: this test's subject -- nuisance sharing across CDE levels -- needs a declared
#: ``q_bounds``, and ``GENERATORS["cde"]`` draws a Gaussian outcome, so declaring one for
#: it would state a support the law does not have (the fold and outcome-scale rules).
_CDE = cde_dgp()
_BOUNDED_CDE = replace(
    _CDE,
    name="bounded_controlled_direct_effect",
    outcome_mean=lambda w, a, z: expit(_CDE.outcome_mean(w, a, z)),
    family="beta",
    concentration=20.0,
)


def _frame():  # type: ignore[no-untyped-def]
    frame, _ = _BOUNDED_CDE.sample(n=400, seed=5)
    return frame, [c for c in frame.columns if c.startswith("W")]


class CountedLogistic(sklearn.linear_model.LogisticRegression):
    """A treatment learner that counts its fits."""

    fits = 0

    def fit(self, X, y, sample_weight=None):  # type: ignore[no-untyped-def]
        CountedLogistic.fits += 1
        return super().fit(X, y, sample_weight)


def _fit(shared: bool, treatment_learner=None):  # type: ignore[no-untyped-def]
    frame, covariates = _frame()
    estimator = TMLE(
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=treatment_learner
        or sklearn.linear_model.LogisticRegression(max_iter=1000),
        intermediate_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        n_folds=4,
        random_state=7,
        q_bounds=(0.0, 1.0),
    )
    if not shared:
        estimator._shares_nuisances_across_levels = lambda: False  # type: ignore[method-assign]
    return estimator.fit(frame, outcome="Y", treatment="A", covariates=covariates, intermediate="Z")


class TestIdentical:
    def test_the_shared_path_changes_no_number(self) -> None:
        """Bit-for-bit, at both levels, for every estimand."""
        shared, separate = _fit(shared=True), _fit(shared=False)
        assert sorted(shared) == sorted(separate) == [0.0, 1.0]
        for level in (0.0, 1.0):
            left, right = shared[level], separate[level]
            assert set(left.estimates) == set(right.estimates)
            for name in left.estimates:
                assert left[name].psi == right[name].psi
                assert left[name].variance == right[name].variance
                np.testing.assert_array_equal(
                    left[name].influence_curve, right[name].influence_curve
                )

    @pytest.mark.parametrize("shared", [True, False])
    def test_the_treatment_model_is_fitted_once_per_fold_for_both_levels(
        self, shared: bool
    ) -> None:
        """One fit per fold; the per-level path, which fits again, shows that the count can move."""
        CountedLogistic.fits = 0
        _fit(shared=shared, treatment_learner=CountedLogistic(max_iter=1000))
        assert CountedLogistic.fits == (4 if shared else 8)

    def test_the_shared_nuisances_really_are_shared(self) -> None:
        """The level-independent arrays must be the same object's values, not a refit."""
        result = _fit(shared=True)
        first, second = result[0.0].nuisance, result[1.0].nuisance
        np.testing.assert_array_equal(first.propensity.values, second.propensity.values)
        np.testing.assert_array_equal(first.folds.assignment, second.folds.assignment)
        assert first.intermediate is not None
        np.testing.assert_array_equal(first.intermediate, second.intermediate)

    def test_only_the_counterfactual_predictions_differ(self) -> None:
        """The outcome regression at the observed treatment is level-independent."""
        result = _fit(shared=True)
        first, second = result[0.0].nuisance, result[1.0].nuisance
        np.testing.assert_array_equal(first.outcome.observed, second.outcome.observed)
        # ...and the counterfactual arms are genuinely different parameters.
        assert not np.array_equal(first.outcome.arms[1.0], second.outcome.arms[1.0])

    def test_the_two_levels_are_different_parameters(self) -> None:
        """A guard on the fixture: if these coincided the test above proves nothing."""
        result = _fit(shared=True)
        assert result[0.0]["ate"].psi != pytest.approx(result[1.0]["ate"].psi, rel=1e-3)


class TestAtLevel:
    def test_a_level_that_is_not_a_level_is_refused_first(self) -> None:
        """``check_level`` guards this before the lookup does, and says more."""
        from cleverly.exceptions import DataError

        result = _fit(shared=True)
        with pytest.raises(DataError, match=r"must be 0\.0 or 1\.0"):
            result[0.0].nuisance.at_level(0.5)

    def test_a_level_that_was_never_computed_is_refused(self) -> None:
        result = _fit(shared=True)
        stripped = replace(result[0.0].nuisance, outcome_by_level={})
        with pytest.raises(KeyError, match="no outcome regression"):
            stripped.at_level(1.0)

    def test_both_levels_round_trip(self) -> None:
        result = _fit(shared=True)
        nuisance = result[0.0].nuisance
        np.testing.assert_array_equal(
            nuisance.at_level(1.0).outcome.arms[1.0], result[1.0].nuisance.outcome.arms[1.0]
        )
        np.testing.assert_array_equal(
            nuisance.at_level(0.0).outcome.arms[1.0], result[0.0].nuisance.outcome.arms[1.0]
        )

    def test_a_plain_fit_carries_no_levels(self) -> None:
        """No intermediate, no per-level bookkeeping.

        A binary outcome, not ``GENERATORS["linear_ate"]``'s Gaussian one: this fit
        cross-fits with ``n_folds=4``, and a cross-fitted continuous outcome needs a
        declared ``q_bounds`` that a binary outcome does not (the fold and outcome-scale rules).
        """
        frame, _ = GENERATORS["binary_outcome"](n=200, seed=1)
        covariates = [c for c in frame.columns if c.startswith("W")]
        result = (
            TMLE(
                outcome_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
                treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
                n_folds=4,
                random_state=7,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=covariates)
            .single()
        )
        assert result.nuisance.outcome_by_level == {}
