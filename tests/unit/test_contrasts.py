"""Contrasts of several estimands, and the joint covariance they need.

``delta_method`` and ``influence_covariance`` were both written, both exported, and
both reachable from nothing.  These tests pin the wiring, and the one that carries
the weight is :meth:`TestAgainstTheClosedForm.test_difference_reproduces_the_ate`:
the ATE has a closed-form influence curve (``IC1 - IC0``) that is checked against
the discrete-law oracle elsewhere, so rebuilding it through the delta method is a
genuine cross-check of the delta method rather than a restatement.

It also pins a limit worth knowing: the default numerical gradient is accurate to
about 1e-10 relative, so a contrast is *not* a drop-in replacement for a closed-form
influence curve at the tolerance the Gateaux tests use.  Supplying the analytic
gradient makes it exact.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import sklearn.linear_model

from cleverly.estimators import TMLE
from tests import discrete_law as law


@pytest.fixture(scope="module")
def result():
    """A fit on the exactly-representable discrete law, with oracle-friendly settings."""
    return (
        TMLE(
            outcome_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
            cross_fit=False,
            estimands="all",
            random_state=0,
        )
        .fit(law.frame(), outcome="Y", treatment="A", covariates=["W"])
        .single()
    )


def difference(p):  # type: ignore[no-untyped-def]
    return p[0] - p[1]


class TestAgainstTheClosedForm:
    def test_difference_reproduces_the_ate(self, result) -> None:  # type: ignore[no-untyped-def]
        """A numerically differentiated contrast against a hand-derived one."""
        contrast = result.contrast(difference, ["ey1", "ey0"])
        ate = result["ate"]
        assert contrast.psi == pytest.approx(ate.psi, abs=1e-14)
        assert contrast.variance == pytest.approx(ate.variance, rel=1e-9)
        # The central-difference gradient is the only source of error here.
        np.testing.assert_allclose(contrast.influence_curve, ate.influence_curve, rtol=0, atol=1e-9)

    def test_an_analytic_gradient_is_exact(self, result) -> None:  # type: ignore[no-untyped-def]
        """With the gradient supplied there is no numerical error left at all."""
        contrast = result.contrast(
            difference, ["ey1", "ey0"], gradient=lambda p: np.array([1.0, -1.0])
        )
        np.testing.assert_array_equal(contrast.influence_curve, result["ate"].influence_curve)

    def test_ratio_reproduces_the_risk_ratio(self, result) -> None:  # type: ignore[no-untyped-def]
        contrast = result.contrast(lambda p: p[0] / p[1], ["ey1", "ey0"])
        assert contrast.psi == pytest.approx(result["rr"].psi, rel=1e-12)

    def test_the_numerical_gradient_is_not_good_enough_for_1e_12(self, result) -> None:  # type: ignore[no-untyped-def]
        """The documented limit, asserted so the docstring cannot quietly rot.

        If this ever starts passing at 1e-14, the default gradient improved and the
        docstring on ``contrast`` should say so.
        """
        contrast = result.contrast(difference, ["ey1", "ey0"])
        error = np.max(np.abs(contrast.influence_curve - result["ate"].influence_curve))
        assert 0.0 < error < 1e-8


def _multiplier(estimate) -> float:  # type: ignore[no-untyped-def]
    """The arm leverage multiplier of ``estimate`` (X151-F5), one without a correction."""
    return 1.0 if estimate.leverage is None else float(estimate.leverage.multiplier)


def _uncorrected(estimate) -> float:  # type: ignore[no-untyped-def]
    return float(estimate.variance / _multiplier(estimate))


class TestCovariance:
    def test_reconstructs_a_known_variance(self, result) -> None:  # type: ignore[no-untyped-def]
        """var(ate) = var(ey1) + var(ey0) - 2 cov, from the joint matrix.

        The identity holds for the curves. Each estimate's arm leverage correction (X151-F5)
        scales its row and column by its own multiplier and the ATE's variance by the
        multiplier of its sparser arm, so the check reads the matrix without them.
        """
        root = np.sqrt([_multiplier(result[name]) for name in ("ey1", "ey0")])
        cov = result.covariance(["ey1", "ey0"]) / np.outer(root, root)
        assert cov.shape == (2, 2)
        rebuilt = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        assert rebuilt == pytest.approx(_uncorrected(result["ate"]), rel=1e-12)

    def test_diagonal_matches_the_individual_variances(self, result) -> None:  # type: ignore[no-untyped-def]
        cov = result.covariance(["ey1", "ey0"])
        assert cov[0, 0] == pytest.approx(result["ey1"].variance, rel=1e-12)
        assert cov[1, 1] == pytest.approx(result["ey0"].variance, rel=1e-12)

    def test_is_symmetric(self, result) -> None:  # type: ignore[no-untyped-def]
        # ``atol=0`` with no ``rtol`` was numpy's default 1e-7 relative -- five orders
        # looser than anything this can plausibly be wrong by, on a quantity built from
        # one Gram product.  Not asserted exact: ``np.cov`` reaches a threaded gemm, and
        # whether C[i, j] and C[j, i] accumulate in the same order is a property of the
        # BLAS rather than of this package.  It is bit-symmetric on the BLAS here.
        cov = result.covariance()
        np.testing.assert_allclose(cov, cov.T, rtol=1e-12, atol=0)

    def test_ignoring_the_covariance_would_be_wrong(self, result) -> None:  # type: ignore[no-untyped-def]
        """The estimands are correlated; treating them as independent inflates var.

        This is the reason ``contrast`` exists rather than leaving users to combine
        two standard errors.
        """
        naive = _uncorrected(result["ey1"]) + _uncorrected(result["ey0"])
        assert naive != pytest.approx(_uncorrected(result["ate"]), rel=1e-3)

    def test_defaults_to_every_estimand(self, result) -> None:  # type: ignore[no-untyped-def]
        assert result.covariance().shape == (len(result.estimates), len(result.estimates))


class TestErrors:
    def test_unknown_estimand_is_refused(self, result) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(KeyError, match="unknown parameter"):
            result.contrast(difference, ["ey1", "nope"])

    def test_empty_selection_is_refused(self, result) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ValueError, match="no parameters"):
            result.covariance([])


class TestClustering:
    def test_the_contrast_uses_the_cluster_level_variance(self) -> None:
        """A contrast must inherit the independent unit, not re-derive it from rows."""
        from cleverly.datasets import GENERATORS

        frame, _ = GENERATORS["clustered"](n=400, seed=9)
        covariates = [c for c in frame.columns if c.startswith("W")]
        result = (
            TMLE(
                outcome_learner=sklearn.linear_model.LinearRegression(),
                treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
                n_folds=4,
                random_state=7,
                cross_fit=False,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=covariates, id="cluster")
            .single()
        )
        contrast = result.contrast(
            difference, ["ey1", "ey0"], gradient=lambda p: np.array([1.0, -1.0])
        )
        assert contrast.n_clusters == result["ate"].n_clusters < result.n
        assert contrast.variance == pytest.approx(result["ate"].variance, rel=1e-12)


@pytest.mark.parametrize(
    ("function", "text"),
    [
        (lambda values: values, "must return one number"),
        (lambda values: np.array([[values[0]]]), "must return one number"),
        (lambda values: float("nan"), "must be finite"),
        (lambda values: float("inf"), "must be finite"),
    ],
    ids=["vector", "matrix", "nan", "inf"],
)
def test_a_contrast_function_must_return_one_finite_number(function: Any, text: str) -> None:
    """X148-F8: a vector or non-finite value is refused by name, not passed on."""
    from cleverly.inference import delta_method

    with pytest.raises(ValueError, match=text):
        delta_method(function, [0.2, 0.4], [np.zeros(3), np.ones(3)])


def test_a_zero_dimensional_contrast_value_is_one_number() -> None:
    from cleverly.inference import delta_method

    value, curve = delta_method(
        lambda v: np.asarray(v[1] - v[0]), [0.2, 0.5], [np.zeros(3), np.ones(3)]
    )
    assert value == pytest.approx(0.3)
    assert curve == pytest.approx(np.ones(3))
