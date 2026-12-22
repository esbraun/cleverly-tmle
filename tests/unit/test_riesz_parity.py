"""The analytic Riesz engine against the shipped point TMLE (T-PAR-P, T-PAR-PW, T-PAR-MTP).

With ``representer=AnalyticRepresenter()`` the Riesz engine reads the shipped regression phase
and builds the representer from the shipped clever covariate on the same arrays, so a fit that
targets every member of its stage group jointly with one pooled coefficient per member must
reproduce the shipped engine exactly: the covariate submodel equals ``TMLE`` by default and the
weighted submodel equals ``TMLE(target_weights=True)``. Parity is ``np.array_equal`` of the
targeted predictions at the observed and the intervention states, the influence curve, the
standard error, the interval and the p-value of every parameter, on fits whose fluctuation moved
(``|epsilon| > 1e-4`` on every column) and converged. The stored stage arrays reproduce the
reported curve, and the support label is the shipped engine's for the same key (plan 6.4).

Each fixture's ``epsilon`` is checked to be nonzero, because parity at ``epsilon = 0`` would not
see the targeting step.

The Riesz engine reads its curve at the fitted mechanism, so the shipped side here runs without
the calibrated variance propensity (X151-F18), which ``TMLE`` applies by default.
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    CounterfactualMean,
    ModifiedTreatmentPolicy,
    OddsRatio,
    PointTreatment,
    RiskRatio,
)
from cleverly.exceptions import CleverlyError
from cleverly.interventions import Shift, Support
from cleverly.riesz import AnalyticRepresenter, RieszResult

pytestmark = pytest.mark.usefixtures("without_propensity_calibration")

#: The named absolute floor of plan section 4.
RIESZ_FLOOR = 1e-10

ANALYTIC = {"representer": AnalyticRepresenter()}


def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@cache
def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Binary, three-arm and continuous-dose treatments, weights and clusters, on one draw.

    The outcome reads an interaction the main-terms outcome learner omits, so the initial
    fit is wrong and the fluctuation moves.
    """
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = (rng.uniform(size=n) < _expit(0.3 + 0.6 * w1 - 0.4 * w2)).astype(float)
    u = rng.uniform(size=n)
    p3 = np.column_stack([np.ones(n), np.exp(0.5 * w1), np.exp(-0.4 * w2)])
    p3 /= p3.sum(axis=1, keepdims=True)
    a3 = (u > p3[:, 0]).astype(int) + (u > p3[:, 0] + p3[:, 1]).astype(int)
    dose = 2.0 + 0.4 * np.tanh(w1) + rng.uniform(-1.4, 1.4, size=n)
    signal = -0.3 + 0.8 * a + 0.5 * w1 - 0.4 * w2 + 0.9 * w1 * w2 + a * (w2**2 - 1.0)
    y = (rng.uniform(size=n) < _expit(signal)).astype(float)
    y3 = (rng.uniform(size=n) < _expit(signal - 0.5 * a + 0.4 * a3)).astype(float)
    yd = (rng.uniform(size=n) < _expit(-1.0 + 0.6 * dose - 0.4 * w1 + 0.7 * w1 * w2)).astype(float)
    yc = 1.0 + a + w1 - w2 + 1.2 * w1 * w2 + rng.normal(size=n)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "A": a,
            "A3": a3,
            "D": dose,
            "Y": y,
            "Y3": y3,
            "YD": yd,
            "YC": yc,
            "wt": rng.uniform(0.3, 3.0, size=n),
            "G": rng.integers(0, 60, size=n),
        }
    )


def _study(**declaration: Any) -> CausalStudy:
    design = {"outcome": "Y", "treatment": "A", "adjustment": ("W1", "W2")} | declaration
    return CausalStudy(_frame(), design=PointTreatment(**design))


def _learners(outcome: str = "binary") -> dict[str, Any]:
    return {
        "outcome_learner": (
            LogisticRegression(max_iter=1000) if outcome == "binary" else LinearRegression()
        ),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "random_state": 0,
    }


def _pair(
    effect: Any,
    *,
    riesz: dict[str, Any] | None = None,
    tmle: dict[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[RieszResult, Any]:
    """The analytic Riesz fit and the shipped fit, on the same learners, folds and seed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = effect.estimate(method="riesz_tmle", **ANALYTIC, **kwargs, **(riesz or {}))
        shipped = effect.estimate(method="tmle", **kwargs, **(tmle or {}))
    return fitted, shipped


def _assert_parity(riesz: RieszResult, shipped: Any) -> None:
    assert isinstance(riesz, RieszResult)
    assert riesz.fitted_method == "riesz_tmle"
    assert list(riesz.estimates) == list(shipped.estimates)
    assert riesz.fluctuations.keys() == shipped.fluctuations.keys()
    for group, fluctuation in riesz.fluctuations.items():
        other = shipped.fluctuations[group]
        assert fluctuation.converged and other.converged
        assert np.min(np.abs(fluctuation.epsilon)) > 1e-4, (group, fluctuation.epsilon)
        assert np.array_equal(fluctuation.epsilon, other.epsilon)
        assert np.array_equal(fluctuation.targeted.observed, other.targeted.observed)
        assert fluctuation.targeted.arms.keys() == other.targeted.arms.keys()
        for level, values in fluctuation.targeted.arms.items():
            assert np.array_equal(values, other.targeted.arms[level]), (group, level)
    for name, estimate in riesz.estimates.items():
        other = shipped.estimates[name]
        assert estimate.psi == other.psi, name
        assert np.array_equal(estimate.influence_curve, other.influence_curve), name
        assert estimate.std_error == other.std_error, name
        assert estimate.ci == other.ci, name
        assert estimate.pvalue == other.pvalue, name
        assert estimate.inference == other.inference, name
        assert estimate.support.label == other.support.label, name
        assert estimate.support.row == other.support.row, name


def _assert_stored_curve(riesz: RieszResult) -> None:
    """Every member's curve recomputed from its stage arrays is the reported one."""
    scaler = riesz.nuisance.scaler
    weights = riesz.data.weights
    by_member = {fit.member: fit for fit in riesz.stacks[0]}
    for fit in riesz.stacks[0]:
        assert fit.stage == 0 and fit.paper_index == 1
        assert np.array_equal(fit.alpha, fit.omega_observed)
        assert np.array_equal(fit.alpha_star, fit.omega_plugin[:, fit.column])
        assert abs(fit.score(weights)) <= 1e-8 * max(1.0, float(np.mean(np.abs(fit.alpha))))
    means = {
        name: estimate
        for name, estimate in riesz.estimates.items()
        if riesz.parameter_keys[name].reference is None
    }
    for name, estimate in means.items():
        member = str(riesz.parameter_keys[name].value)
        fit = by_member[member]
        psi = float(np.average(fit.targeted_plugin, weights=weights))
        stored = fit.curve(weights, psi) * scaler.range
        np.testing.assert_allclose(
            stored, estimate.influence_curve, rtol=1e-12, atol=1e3 * RIESZ_FLOOR
        )


# ------------------------------------------------------------------ T-PAR-P


@pytest.mark.parametrize("cross_fit", [True, False], ids=["cross-fit", "single fit"])
@pytest.mark.parametrize(
    "estimand", [ATE, RiskRatio, OddsRatio, CounterfactualMean], ids=lambda e: e.__name__
)
def test_the_covariate_submodel_is_the_shipped_tmle(estimand: Any, cross_fit: bool) -> None:
    effect = _study().identify(estimand())
    folds = {"n_folds": 5} if cross_fit else {"cross_fit": False}
    riesz, shipped = _pair(effect, **_learners(), **folds)
    _assert_parity(riesz, shipped)
    assert riesz.config.cross_fit is cross_fit
    if estimand is CounterfactualMean:
        _assert_stored_curve(riesz)


@pytest.mark.parametrize("estimand", [ATE, CounterfactualMean], ids=lambda e: e.__name__)
def test_three_arms_are_one_stage_group(estimand: Any) -> None:
    effect = _study(treatment="A3", outcome="Y3").identify(estimand())
    riesz, shipped = _pair(effect, **_learners(), n_folds=4)
    _assert_parity(riesz, shipped)
    assert len(riesz.stacks[0]) == 3
    assert {fit.group for fit in riesz.stacks[0]} == {"mean"}
    if estimand is CounterfactualMean:
        _assert_stored_curve(riesz)


@pytest.mark.parametrize("cross_fit", [True, False], ids=["cross-fit", "single fit"])
def test_hajek_weights(cross_fit: bool) -> None:
    effect = _study(weights="wt").identify(CounterfactualMean())
    folds = {"n_folds": 5} if cross_fit else {"cross_fit": False}
    riesz, shipped = _pair(effect, **_learners(), **folds)
    assert riesz.data.is_weighted
    _assert_parity(riesz, shipped)
    _assert_stored_curve(riesz)


def test_clusters() -> None:
    effect = _study(cluster="G").identify(ATE())
    riesz, shipped = _pair(effect, **_learners(), n_folds=5)
    assert riesz.data.cluster is not None
    _assert_parity(riesz, shipped)
    assert riesz["ate"].reference_df == shipped["ate"].reference_df


def test_a_continuous_outcome_on_declared_bounds() -> None:
    effect = _study(outcome="YC").identify(CounterfactualMean())
    riesz, shipped = _pair(effect, **_learners("continuous"), n_folds=5, q_bounds=(-15.0, 15.0))
    _assert_parity(riesz, shipped)
    _assert_stored_curve(riesz)


# ------------------------------------------------------------------ T-PAR-PW


@pytest.mark.parametrize("estimand", [ATE, CounterfactualMean], ids=lambda e: e.__name__)
@pytest.mark.parametrize("weights", [None, "wt"], ids=["unweighted", "weighted"])
def test_the_weighted_submodel_is_the_shipped_target_weights_fit(
    estimand: Any, weights: str | None
) -> None:
    effect = _study(weights=weights).identify(estimand())
    riesz, shipped = _pair(
        effect,
        **_learners(),
        n_folds=5,
        riesz={"submodel": "weighted"},
        tmle={"target_weights": True},
    )
    assert riesz.submodel == "weighted"
    _assert_parity(riesz, shipped)
    if estimand is CounterfactualMean:
        _assert_stored_curve(riesz)


def test_the_two_submodels_differ_off_the_shipped_default() -> None:
    """The nonzero witness for T-PAR-PW: weighted and covariate fits move differently."""
    effect = _study().identify(ATE())
    covariate, _ = _pair(effect, **_learners(), n_folds=5)
    weighted, _ = _pair(effect, **_learners(), n_folds=5, riesz={"submodel": "weighted"})
    gap = np.max(
        np.abs(
            covariate.fluctuations["mean"].targeted.observed
            - weighted.fluctuations["mean"].targeted.observed
        )
    )
    assert gap > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ T-PAR-MTP


def _dose_effect() -> Any:
    study = _study(
        outcome="YD", treatment="D", treatment_kind="continuous", treatment_support=Support(-1, 6)
    )
    return study.identify(
        ModifiedTreatmentPolicy(
            [Shift(0.5, cap=None, name="up"), Shift(-0.5, cap=None, name="down")]
        )
    )


@pytest.mark.parametrize("cross_fit", [True, False], ids=["cross-fit", "single fit"])
def test_two_shifts_are_fluctuated_jointly_as_the_shipped_mtp_fit(cross_fit: bool) -> None:
    folds = {"n_folds": 4} if cross_fit else {"cross_fit": False}
    riesz, shipped = _pair(_dose_effect(), **_learners(), **folds)
    _assert_parity(riesz, shipped)
    fits = riesz.stacks[0]
    assert [fit.member for fit in fits] == ["up", "down"]
    assert {fit.group for fit in fits} == {"mtp"}
    # One pooled coefficient per member, shared by both records of the group.
    assert fits[0].fluctuation is fits[1].fluctuation
    assert fits[0].epsilon.shape == (2,)
    # A policy's representer differs at the observed and the shifted state.
    assert np.max(np.abs(fits[0].alpha - fits[0].alpha_star)) > 1e3 * RIESZ_FLOOR
    _assert_stored_curve(riesz)


# ------------------------------------------------------------------ the designed break (D8)


def test_a_constant_arm_cell_breaks_parity_by_design() -> None:
    # D8 refuses a fluctuation with no root inside the clip, which a yes/no outcome constant
    # on an arm gives; the shipped fit reports that point estimate without an interval.
    frame = _frame().assign(Y=lambda f: np.where(f["A"] == 1.0, 1.0, f["Y"]))
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    ).identify(ATE())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shipped = effect.estimate(method="tmle", **_learners())
        with pytest.raises(CleverlyError, match="no direction to solve along"):
            effect.estimate(method="riesz_tmle", **ANALYTIC, **_learners())
    assert shipped.estimates["ate"].inference == "constant_arm_cell_plugin"
