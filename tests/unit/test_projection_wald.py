"""Intercept selection and covariance in projection Wald tests."""

from dataclasses import replace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from cleverly import effect_curves
from cleverly._inference_status import STACK_FAILURE_STATUS
from cleverly.bases import Linear, Modifiers
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.inference._joint_reference import joint_p_value
from tests.unit.test_projection_compositions import binary_frame, declared, matrix_rule, points

SLOPES = ("W2", "W1")
KEYS = [f"cate_projection[{term}]" for term in SLOPES]


@pytest.fixture(scope="module", params=[1, 3])
def projection(request: pytest.FixtureRequest) -> Any:
    with (
        patch.object(
            LogisticRegression, "fit", autospec=True, side_effect=LogisticRegression.fit
        ) as train,
        patch.object(
            LogisticRegression,
            "predict_proba",
            autospec=True,
            side_effect=LogisticRegression.predict_proba,
        ) as predict,
    ):
        estimator = TMLE(
            outcome_learner=LogisticRegression(max_iter=2000),
            treatment_learner=LogisticRegression(max_iter=2000),
            cross_fit=True,
            n_folds=3,
            repeats=request.param,
            effect_modification=declared(
                "difference", Linear(list(SLOPES)), Modifiers(list(SLOPES))
            ),
            random_state=4,
        )
        fit = estimator.fit(binary_frame(), outcome="Y", treatment="A").single()
        assert train.called and predict.called
        yield fit, train, predict


def test_wald_scans_once_per_call(projection: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fit, train, predict = projection
    model = fit.nuisance.effect_modification
    getter = type(model).intercept_columns.fget
    reads = 0

    def counted(self: Any) -> tuple[int, ...]:
        nonlocal reads
        if self is model:
            reads += 1
        return getter(self)

    calls = train.call_count, predict.call_count
    monkeypatch.setattr(type(model), "intercept_columns", property(counted))
    if len(fit.repeats) > 1:
        draws = list(fit.repeats)
        withheld = dict(draws[1].estimates)
        withheld[KEYS[0]] = replace(withheld[KEYS[0]], inference=STACK_FAILURE_STATUS)
        draws[1] = replace(draws[1], estimates=withheld)
        with pytest.raises(CapabilityError, match=r"heterogeneity_test\(\) is not defined here"):
            replace(fit, repeats=tuple(draws)).heterogeneity_test()
        assert reads == 0
        assert calls == (train.call_count, predict.call_count)
    for count in (1, 2):
        fit.heterogeneity_test()
        assert reads == count
        assert calls == (train.call_count, predict.call_count)


def test_wald_selected_covariance(projection: Any) -> None:
    fit, _, _ = projection
    beta = points(fit, KEYS)
    assert np.all(beta != 0) and beta[0] != beta[1]
    curves = np.column_stack([fit.estimates[k].influence_curve for k in KEYS])
    central = np.cov(curves, rowvar=False) / len(curves)
    repeated = len(fit.repeats) > 1
    expected = matrix_rule([draw.estimates for draw in fit.repeats], KEYS) if repeated else central
    assert abs(expected[0, 1]) > 1e-10
    statistic = beta @ np.linalg.solve(expected, beta)
    if repeated:
        assert abs(beta @ np.linalg.solve(central, beta) - statistic) / statistic > 1e-6

    matrices = []

    def record(original: Any) -> Any:
        def forward(*args: Any, **kwargs: Any) -> Any:
            matrix = original(*args, **kwargs)
            matrices.append(matrix)
            return matrix

        return forward

    with (
        patch.object(
            effect_curves,
            "estimate_covariance",
            side_effect=record(effect_curves.estimate_covariance),
        ) as ordinary,
        patch.object(
            type(fit), "covariance", autospec=True, side_effect=record(type(fit).covariance)
        ) as median,
    ):
        test = fit.heterogeneity_test()
        if repeated:
            median.assert_called_once_with(fit, KEYS)
            ordinary.assert_not_called()
        else:
            ordinary.assert_called_once_with(fit.estimates, KEYS, cluster=None)
            median.assert_not_called()
    np.testing.assert_allclose(matrices[0], expected, rtol=1e-10)
    assert test.terms == SLOPES
    assert test.scale == "difference"
    assert test.df == 2
    assert test.reference_df is None
    assert test.residual_margin == 0
    assert test.statistic == pytest.approx(statistic, rel=1e-10)
    # The covariance is estimated, so the p-value reads the law of the statistic under it.
    slopes = [[draw.estimates[key].deciding[0] for key in KEYS] for draw in fit.repeats]
    read = max(
        joint_p_value(statistic, parts[0].design, np.stack([p.coefficients for p in parts])).value
        for parts in slopes
    )
    assert test.reference == "simulated covariance"
    assert test.p_value == pytest.approx(read, rel=1e-10, abs=0)
    assert test.p_value > 1.02 * chi2.sf(statistic, 2)


def with_design(fit: Any, terms: tuple[str, ...], design: np.ndarray) -> Any:
    model = replace(fit.nuisance.effect_modification, terms=terms, design=design)
    draws = tuple(
        replace(draw, nuisance=replace(draw.nuisance, effect_modification=model))
        for draw in fit.repeats
    )
    return replace(fit, repeats=draws)


def test_named_and_numeric_intercepts(projection: Any) -> None:
    fit, _, _ = projection
    model = fit.nuisance.effect_modification
    design = model.design.copy()
    design[:, 0] = 0.5
    design[:, 1] = 2.0
    design[:, 2] = 1.0
    design[0, 2] += 1e-8
    changed = with_design(fit, model.terms, design)
    assert changed.nuisance.effect_modification.intercept_columns == (0, 2)
    assert replace(model, design=design[:0]).intercept_columns == (0,)
    with patch.object(
        type(fit), "covariance", autospec=True, side_effect=type(fit).covariance
    ) as covariance:
        test = changed.heterogeneity_test()
        if len(fit.repeats) > 1:
            covariance.assert_called_once_with(changed, KEYS[:1])
    assert test.terms == SLOPES[:1]
    expected = fit.estimates[KEYS[0]].psi ** 2 / fit.covariance(KEYS[:1])[0, 0]
    assert test.statistic == pytest.approx(expected, rel=1e-10)


def test_intercept_refusals(projection: Any) -> None:
    fit, _, _ = projection
    model = fit.nuisance.effect_modification
    missing = with_design(fit, SLOPES, model.design[:, 1:])
    only = with_design(fit, model.terms, np.ones_like(model.design))
    with patch.object(
        type(fit), "covariance", autospec=True, side_effect=type(fit).covariance
    ) as covariance:
        with pytest.raises(
            CapabilityError,
            match="the basis has no non-constant term, so there is no heterogeneity to test",
        ) as exc:
            only.heterogeneity_test()
        assert exc.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        covariance.assert_not_called()
        with pytest.raises(
            CapabilityError,
            match="the basis has no intercept column, so its coefficients being zero says the contrast is zero, "
            "not that it is constant; a test of heterogeneity needs the constant function "
            "to be one term of the basis, so that the other terms carry only the variation",
        ) as exc:
            missing.heterogeneity_test()
        assert exc.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        if len(fit.repeats) > 1:
            covariance.assert_called_once_with(missing, KEYS)


@pytest.mark.parametrize(
    ("value", "message"),
    [(1.0, "has rank 1, so the Wald statistic is undefined"), (np.nan, "is not finite")],
)
def test_invalid_wald_covariance(projection: Any, value: float, message: str) -> None:
    fit, _, _ = projection
    owner, method = (
        (type(fit), "covariance")
        if len(fit.repeats) > 1
        else (effect_curves, "estimate_covariance")
    )
    with (
        patch.object(owner, method, return_value=np.full((2, 2), value)),
        pytest.raises(
            DataError, match=f"the joint covariance of the 2 tested coefficients {message}"
        ),
    ):
        fit.heterogeneity_test()
