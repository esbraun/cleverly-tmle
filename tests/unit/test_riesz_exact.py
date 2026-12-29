"""One-stage Riesz fits on finite laws the sample realises exactly (T-GATEAUX, T-REMAINDER).

The influence curve of a Riesz fit is recomputed from its stored stage arrays,

.. code-block:: text

    D = w * (omega_observed * 1(R) * (Z - Q*_observed) + P* - psi*)

and at the oracle nuisances of a law the sample realises exactly it must be the efficient
influence function, which :mod:`tests.discrete_law` and :mod:`tests.discrete_law_multi` compute
by a complex-step Gateaux derivative of the parameter written longhand (T-GATEAUX). The stored
arrays are read, never the reported curve, so a stored representer that disagrees with the one
targeting used fails here even when the reported curve is right.

At wrong nuisances, both the regression and the representer wrong in every cell, the stored
arrays must satisfy the one-stage remainder identity of Balkus, Testa and Hejazi (2026,
Remark 2), the product form of Chernozhukov, Newey and Singh (2022, equation (2.5)):

.. code-block:: text

    psi* - psi_0 + P_0 D(P*) = E_0[(alpha_n - alpha_0)(Q_0 - Q*_n)]

to ``1e-12`` (T-REMAINDER). Each identity has a deliberate mutation that must break it by more
than ``1e3`` times the floor: a flipped sign of the residual term for the Gateaux check, and the
observed-state plug-in ``Q*(A, W)`` in place of ``P* = Q*(a, W)`` for the remainder. Both terms
are nonzero on these laws: the residual has nonzero variance in every cell, and the plug-in
differs from the observed-state prediction on every row of the other arm.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator

import tests.discrete_law_shift as shift_law
from cleverly import ATE, CausalStudy, CounterfactualMean, OddsRatio, PointTreatment, RiskRatio
from cleverly.data import CausalData
from cleverly.fluctuation.iterative import InitialFit
from cleverly.fluctuation.submodel import submodel_for
from cleverly.interventions import PolicySet, Shift
from cleverly.learners.density import ConditionalDensity
from cleverly.riesz import AnalyticRepresenter, RieszResult, RieszStageFit
from cleverly.riesz.engine import stage_records
from cleverly.riesz.targeting import solve_stage
from cleverly.utils.bounds import OutcomeFloor
from tests import discrete_law as law
from tests import discrete_law_multi as multi
from tests.conftest import OracleOutcome, OracleTreatment

#: The named absolute floor of plan section 4. Every mutation must move its statistic by at
#: least ``1e3`` times it.
RIESZ_FLOOR = 1e-10

ESTIMANDS = {
    "ey[0]": CounterfactualMean,
    "ey[1]": CounterfactualMean,
    "ate": ATE,
    "rr": RiskRatio,
    "or": OddsRatio,
}


def _fit(study: CausalStudy, estimand: Any, outcome: Any, treatment: Any) -> RieszResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(estimand).estimate(
            method="riesz_tmle",
            representer=AnalyticRepresenter(),
            outcome_learner=outcome,
            treatment_learner=treatment,
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        )


def _binary_study() -> CausalStudy:
    return CausalStudy(
        law.frame(), design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    )


def _member_curves(
    result: RieszResult,
    *,
    sign: float = 1.0,
    plugin: str = "intervention",
    flipped: tuple[str, ...] = (),
) -> dict[str, tuple[float, np.ndarray]]:
    """Each member's targeted mean and its curve from the stored arrays, on the outcome scale.

    ``sign`` flips the residual term, ``flipped`` flips the representer of the members it
    names, and ``plugin="observed"`` reads ``Q*(A, W)`` for ``P*``: the deliberate mutations
    of this module.
    """
    weights = result.data.weights
    scale = result.nuisance.scaler.range
    curves = {}
    for fit in result.stacks[0]:
        state = fit.targeted_plugin if plugin == "intervention" else fit.targeted_observed
        psi = float(np.average(state, weights=weights))
        residual = np.where(fit.residual_rows, fit.residual_source - fit.targeted_observed, 0.0)
        member_sign = -sign if fit.member in flipped else sign
        curve = weights * (member_sign * fit.omega_observed * residual + state - psi)
        curves[fit.member] = (psi, curve * scale)
    return curves


def _contrast(name: str, curves: dict[str, tuple[float, np.ndarray]]) -> np.ndarray:
    """The curve of one binary-law parameter, by the delta method written out by hand."""
    (psi0, d0), (psi1, d1) = curves["0"], curves["1"]
    if name in ("ey[0]", "ey[1]"):
        return d1 if name == "ey[1]" else d0
    if name == "ate":
        return d1 - d0
    if name == "rr":
        return d1 / psi1 - d0 / psi0
    if name == "or":
        return d1 / (psi1 * (1.0 - psi1)) - d0 / (psi0 * (1.0 - psi0))
    raise KeyError(name)


# ------------------------------------------------------------------ T-GATEAUX, one stage


@pytest.fixture(scope="module")
def binary_fits() -> dict[str, RieszResult]:
    dgp = law.DiscreteLaw()
    study = _binary_study()
    return {
        name: _fit(study, estimand(), OracleOutcome(dgp), OracleTreatment(dgp))
        for name, estimand in ESTIMANDS.items()
    }


@pytest.mark.parametrize("name", list(ESTIMANDS))
def test_the_stored_curve_is_the_gateaux_derivative(
    binary_fits: dict[str, RieszResult], name: str
) -> None:
    result = binary_fits[name]
    assert np.max(np.abs(result.fluctuations["mean"].epsilon)) <= 1e-12
    expected = law.eif(name)
    stored = _contrast(name, _member_curves(result))[law.first_row_of()]
    np.testing.assert_allclose(stored, expected, rtol=1e-8, atol=1e3 * RIESZ_FLOOR)
    reported = np.asarray(result.estimates[name].influence_curve)[law.first_row_of()]
    np.testing.assert_allclose(reported, expected, rtol=1e-8, atol=1e3 * RIESZ_FLOOR)


@pytest.mark.parametrize("name", list(ESTIMANDS))
def test_a_flipped_residual_sign_fails_the_gateaux_check(
    binary_fits: dict[str, RieszResult], name: str
) -> None:
    flipped = _contrast(name, _member_curves(binary_fits[name], sign=-1.0))[law.first_row_of()]
    assert np.max(np.abs(flipped - law.eif(name))) > 1e3 * RIESZ_FLOOR


def test_a_flipped_arm_0_representer_fails_the_ate_gateaux_check(
    binary_fits: dict[str, RieszResult],
) -> None:
    # T-SIGN. Each arm's score is solved along its own column, so flipping arm 0's
    # representer leaves every score and the curve mean at zero; the curve itself moves.
    result = binary_fits["ate"]
    flipped = _member_curves(result, flipped=("0",))
    curve = _contrast("ate", flipped)[law.first_row_of()]
    assert np.max(np.abs(curve - law.eif("ate"))) > 1e3 * RIESZ_FLOOR
    assert abs(float(np.mean(_contrast("ate", flipped)))) < 1e3 * RIESZ_FLOOR


def test_each_arm_is_one_member_of_one_stage_group(binary_fits: dict[str, RieszResult]) -> None:
    fits = binary_fits["ate"].stacks[0]
    assert [fit.member for fit in fits] == ["0", "1"]
    treated = law.frame()["A"].to_numpy() == 1.0
    g = law.G_EXACT[law.frame()["W"].to_numpy().astype(int)]
    np.testing.assert_allclose(fits[1].alpha, np.where(treated, 1.0 / g, 0.0), rtol=1e-14)
    np.testing.assert_allclose(fits[1].alpha_star, 1.0 / g, rtol=1e-14)
    np.testing.assert_allclose(fits[0].alpha_star, 1.0 / (1.0 - g), rtol=1e-14)


@pytest.mark.parametrize("name", ["ey[0]", "ey[1]", "ey[2]", "ate[2 vs 0]", "ate[1 vs 0]"])
def test_three_arms_match_the_gateaux_derivative(name: str) -> None:
    study = CausalStudy(
        multi.frame(), design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    )
    estimand = CounterfactualMean() if name.startswith("ey") else ATE(reference="low")
    result = _fit(study, estimand, multi.OracleMultiOutcome(), multi.OracleMultiTreatment())
    curves = _member_curves(result)
    expected = multi.eif(name)
    first = np.concatenate(
        [[0], np.cumsum([multi.COUNTS[cell] for cell in multi.SUPPORT])[:-1]]
    ).astype(int)
    stem, _, rest = name.partition("[")
    arms = [multi.LABELS[int(part)] for part in rest[:-1].split(" vs ")]
    stored = curves[arms[0]][1] if stem == "ey" else curves[arms[0]][1] - curves[arms[1]][1]
    np.testing.assert_allclose(stored[first], expected, rtol=1e-8, atol=1e3 * RIESZ_FLOOR)
    assert np.max(np.abs(-stored[first] - expected)) > 1e3 * RIESZ_FLOOR


def _shift_records() -> tuple[tuple[RieszStageFit, ...], np.ndarray]:
    """The stored arrays of a two-shift group on the exact dose law, at its true nuisances."""
    frame = shift_law.frame()
    covariate = frame["W"].to_numpy().astype(int)
    dose = frame["A"].to_numpy(dtype=float)
    outcome = frame["Y"].to_numpy(dtype=float)
    index = np.rint(dose).astype(int)
    density = ConditionalDensity(
        shift_law.bins(shift_law.G[covariate]), shift_law.EDGES, shift_law.OCCUPIED
    )
    shifts = (
        Shift(shift_law.DELTA, cap=shift_law.CAP, name="+1"),
        Shift(shift_law.DELTA, cap=shift_law.CAP_TIGHT, name="+1 (cap 2)"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CausalData.from_arrays(
            outcome, dose, covariate.reshape(-1, 1).astype(float), treatment_kind="continuous"
        )
        policies = PolicySet.evaluate(shifts, data, density)
    initial = InitialFit(
        shift_law.Q[covariate, index],
        {
            float(code): shift_law.Q[covariate, np.asarray(shift_law.POLICIES[name])[index]]
            for code, name in policies.labels.items()
        },
    )
    submodel = submodel_for(
        "mtp", dose, np.zeros((dose.size, 0)), arms=(), policies=policies.design
    )
    rows = np.ones(dose.size, dtype=bool)
    weights = np.ones(dose.size)
    fluctuation = solve_stage(
        outcome,
        initial,
        submodel,
        weights,
        rows,
        form="covariate",
        kind="logistic",
        floor=OutcomeFloor.fixed(0.9995),
        max_iter=20,
        tol=1e-10,
    )
    records = stage_records(
        submodel,
        initial,
        fluctuation,
        members=[policies.labels[float(code)] for code in range(submodel.dim)],
        residual_source=outcome,
        residual_rows=rows,
        folds=np.zeros(dose.size, dtype=int),
        representer="analytic",
    )
    return records, weights


@pytest.mark.parametrize("member", ["+1", "+1 (cap 2)"])
def test_a_shift_member_matches_the_gateaux_derivative(member: str) -> None:
    records, weights = _shift_records()
    fit = next(fit for fit in records if fit.member == member)
    assert np.max(np.abs(fit.epsilon)) <= 1e-12
    # The policy's representer differs between the observed and the shifted dose.
    assert np.max(np.abs(fit.alpha - fit.alpha_star)) > 1e3 * RIESZ_FLOOR
    psi = float(np.average(fit.targeted_plugin, weights=weights))
    stored = fit.curve(weights, psi)[shift_law.first_row_of()]
    expected = shift_law.eif(f"ey_policy[{member}]")
    np.testing.assert_allclose(stored, expected, rtol=1e-8, atol=1e3 * RIESZ_FLOOR)
    # The mutation: the observed-dose regression for the plug-in.
    observed = fit.targeted_observed
    wrong = weights * (
        fit.omega_observed * (fit.residual_source - observed)
        + observed
        - np.average(observed, weights=weights)
    )
    assert np.max(np.abs(wrong[shift_law.first_row_of()] - expected)) > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ T-REMAINDER, one stage


class _WrongTreatment(BaseEstimator):
    """A propensity wrong in every cell of the binary law, written out by hand."""

    def __init__(self, g: Any) -> None:
        self.g = g

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _WrongTreatment:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        p = np.asarray(self.g)[np.rint(np.asarray(X, dtype=float)[:, 0]).astype(int)]
        return np.column_stack([1.0 - p, p])


class _WrongOutcome(BaseEstimator):
    """A regression wrong in every cell of the binary law, written out by hand."""

    def __init__(self, q: Any) -> None:
        self.q = q

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _WrongOutcome:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        a, w = design[:, 0].astype(int), np.rint(design[:, 1]).astype(int)
        return np.asarray(self.q)[w, a]

    def predict_proba(self, X: Any) -> Any:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> Any:
        return self._mean(X)


#: Wrong in every cell, so the representer error and the regression error are nonzero at
#: every support point.
WRONG_G = np.array([0.55, 0.45, 0.40])
WRONG_Q = np.array([[0.30, 0.55], [0.35, 0.65], [0.45, 0.70]])


@pytest.fixture(scope="module")
def wrong_fits() -> dict[str, RieszResult]:
    study = _binary_study()
    return {
        name: _fit(study, ESTIMANDS[name](), _WrongOutcome(WRONG_Q), _WrongTreatment(WRONG_G))
        for name in ("ey[0]", "ey[1]")
    }


def _remainder_sides(fit: RieszStageFit, arm: int, *, plugin: str) -> tuple[float, float]:
    """Both sides of the identity at the support points, from the stored arrays."""
    first = law.first_row_of()
    probs = np.array([law.PROBS[w, a, y] for w, a, y in law.SUPPORT])
    w_of = np.array([w for w, _, _ in law.SUPPORT])
    a_of = np.array([a for _, a, _ in law.SUPPORT])
    y_of = np.array([y for _, _, y in law.SUPPORT], dtype=float)
    alpha_n = fit.omega_observed[first]
    q_star = fit.targeted_observed[first]
    state = fit.targeted_plugin if plugin == "intervention" else fit.targeted_observed
    p_star = state[first]
    psi_star = float(np.mean(state))
    psi_0 = float(law.functional(law.PROBS, f"ey[{arm}]"))
    d_star = alpha_n * (y_of - q_star) + p_star - psi_star
    left = psi_star - psi_0 + float(np.sum(probs * d_star))
    alpha_0 = (a_of == arm) / np.where(arm == 1, law.G_EXACT[w_of], 1.0 - law.G_EXACT[w_of])
    q_0 = law.Q_EXACT[w_of, a_of]
    right = float(np.sum(probs * (alpha_n - alpha_0) * (q_0 - q_star)))
    return left, right


@pytest.mark.parametrize("arm", [0, 1])
def test_the_stored_arrays_satisfy_the_product_remainder(
    wrong_fits: dict[str, RieszResult], arm: int
) -> None:
    result = wrong_fits[f"ey[{arm}]"]
    fit = next(fit for fit in result.stacks[0] if fit.member == str(arm))
    # Both nuisances are wrong at every support point, and the fluctuation moved.
    first = law.first_row_of()
    w_of = np.array([w for w, _, _ in law.SUPPORT])
    a_of = np.array([a for _, a, _ in law.SUPPORT])
    g_0 = np.where(arm == 1, law.G_EXACT[w_of], 1.0 - law.G_EXACT[w_of])
    assert np.min(np.abs(fit.alpha_star[first] - 1.0 / g_0)) > 1e-3
    assert np.min(np.abs(fit.targeted_observed[first] - law.Q_EXACT[w_of, a_of])) > 1e-3
    assert np.max(np.abs(fit.epsilon)) > 1e-4
    left, right = _remainder_sides(fit, arm, plugin="intervention")
    assert abs(right) > 1e3 * RIESZ_FLOOR
    assert left == pytest.approx(right, rel=1e-12, abs=1e-12)
    assert result.estimates[f"ey[{arm}]"].psi == pytest.approx(
        float(np.mean(fit.targeted_plugin)), abs=1e-14
    )


@pytest.mark.parametrize("arm", [0, 1])
def test_the_observed_state_plug_in_breaks_the_remainder(
    wrong_fits: dict[str, RieszResult], arm: int
) -> None:
    result = wrong_fits[f"ey[{arm}]"]
    fit = next(fit for fit in result.stacks[0] if fit.member == str(arm))
    left, right = _remainder_sides(fit, arm, plugin="observed")
    assert abs(left - right) > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ T-UNION, one stage


@pytest.mark.parametrize("name", ["ey[0]", "ey[1]", "ate"])
def test_one_right_nuisance_removes_the_bias(name: str) -> None:
    dgp = law.DiscreteLaw()
    study = _binary_study()
    truth = float(law.functional(law.PROBS, name))
    estimand = ESTIMANDS[name]()
    wrong_q, wrong_g = _WrongOutcome(WRONG_Q), _WrongTreatment(WRONG_G)
    for outcome, treatment in ((wrong_q, OracleTreatment(dgp)), (OracleOutcome(dgp), wrong_g)):
        psi = _fit(study, estimand, outcome, treatment).estimates[name].psi
        assert psi == pytest.approx(truth, abs=1e-9)
    # Both wrong: the product remainder is nonzero.
    both = _fit(study, estimand, wrong_q, wrong_g).estimates[name].psi
    assert abs(both - truth) > 1e3 * RIESZ_FLOOR
