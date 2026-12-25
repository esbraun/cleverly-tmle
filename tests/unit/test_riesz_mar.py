"""The Riesz engine with an outcome missing at random (T-PAR-MAR, T-MASK, T-DMAP-ROWS).

A point arm mean or a modified treatment policy with the outcome observed on ``C = 1`` only is
one stage whose moment rows ``A`` are every row and whose residual rows ``R`` are ``C = 1``
(Balkus, Testa and Hejazi 2026, section 5.1, eq. 7). The representer of arm ``a`` is
``1(C = 1) 1(A = a) / {g(a | W) pi(a, W)}``:

- the analytic route composes it from a treatment factor and an observation factor, each
  recorded, and must reproduce the shipped TMLE with ``missingness=`` exactly (T-PAR-MAR);
- at the true nuisances of :mod:`tests.discrete_law_mar`, whose observation depends on both
  ``A`` and ``W``, its stored curve is the efficient influence function (T-GATEAUX), and with
  both nuisances wrong its stored arrays satisfy the product remainder (T-REMAINDER);
- an unobserved row contributes no residual and receives the plug-in update ``P*`` (T-MASK);
- the direct route learns the product with the cell ``1(C = 1) 1(A = a)`` over every row and
  fits no observation model. The population solve over ``A`` returns the representer, and the
  same solve over ``R`` returns ``1(A = a) / P(A = a | W, C = 1)``, a different function
  (T-DMAP-ROWS). The same holds at a censored node of ``NESTED3``.

Each identity carries a mutation that must move its statistic by more than ``1e3`` times the
floor. The direct route's block of a member at another arm's state is zero, and a mutation that
makes it nonzero fails the longhand plug-in check (implementation review 1, M1).
"""

from __future__ import annotations

import warnings
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

import tests.discrete_law_riesz_nested as nested_law
from cleverly import ATE, CausalStudy, CounterfactualMean, ModifiedTreatmentPolicy, PointTreatment
from cleverly.exceptions import DataError
from cleverly.fluctuation.submodel import Submodel
from cleverly.interventions import Shift, Support
from cleverly.riesz import AnalyticRepresenter, RieszResult, RieszStageFit
from cleverly.riesz.direct import PointHistory, point_history
from cleverly.riesz.targeting import solve_stage
from cleverly.utils.bounds import OutcomeFloor
from tests import discrete_law_mar as law
from tests.conftest import OracleMissingness, OracleOutcome, OracleTreatment
from tests.unit._riesz_dense import moments
from tests.unit.test_riesz_parity import _assert_parity, _assert_stored_curve, _frame

#: The named absolute floor of plan section 4.
RIESZ_FLOOR = 1e-10

ANALYTIC = {"representer": AnalyticRepresenter()}


@cache
def _mar_frame() -> pd.DataFrame:
    """The parity draw with an observation indicator that reads the treatment and ``W1``."""
    frame = _frame().copy()
    rng = np.random.default_rng(7)
    p = expit(0.9 - 0.7 * frame["A"] + 0.6 * frame["W1"] - 0.3 * frame["D"] + 0.6)
    seen = rng.uniform(size=len(frame)) < p
    frame["R"] = seen.astype(float)
    for column in ("Y", "YD", "Y3"):
        frame[column] = np.where(seen, frame[column], np.nan)
    return frame


def _study(**declaration: Any) -> CausalStudy:
    design = {
        "outcome": "Y",
        "treatment": "A",
        "adjustment": ("W1", "W2"),
        "missingness": "R",
    } | declaration
    return CausalStudy(_mar_frame(), design=PointTreatment(**design))


LEARNERS = {
    "outcome_learner": LogisticRegression(max_iter=1000),
    "treatment_learner": LogisticRegression(max_iter=1000),
    "missingness_learner": LogisticRegression(max_iter=1000),
    "random_state": 0,
}


def _pair(effect: Any, **kwargs: Any) -> tuple[RieszResult, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        riesz = effect.estimate(method="riesz_tmle", **ANALYTIC, **LEARNERS, **kwargs)
        shipped = effect.estimate(method="tmle", **LEARNERS, **kwargs)
    return riesz, shipped


def _assert_components(fit: RieszStageFit) -> None:
    """The recorded factors multiply to the stored representer."""
    assert [component.name for component in fit.components] == ["treatment", "observation"]
    observed = np.prod([component.observed for component in fit.components], axis=0)
    star = np.prod([component.intervention[:, 0] for component in fit.components], axis=0)
    np.testing.assert_allclose(observed, fit.alpha, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(star, fit.alpha_star, rtol=1e-12, atol=0.0)
    # The observation factor is zero off the residual rows and nonconstant on them.
    observation = fit.components[1]
    assert np.all(observation.observed[~fit.residual_rows] == 0.0)
    assert np.ptp(observation.intervention[:, 0]) > 1e-3


# ------------------------------------------------------------------ T-PAR-MAR


# RieszTMLE reads the fitted propensity in its curve, so the parity is with that curve.
@pytest.mark.usefixtures("without_propensity_calibration")
@pytest.mark.parametrize("cross_fit", [True, False], ids=["cross-fit", "single fit"])
@pytest.mark.parametrize("estimand", [ATE, CounterfactualMean], ids=lambda e: e.__name__)
def test_the_analytic_missing_outcome_fit_is_the_shipped_tmle(
    estimand: Any, cross_fit: bool
) -> None:
    effect = _study().identify(estimand())
    folds = {"n_folds": 5} if cross_fit else {"cross_fit": False}
    riesz, shipped = _pair(effect, **folds)
    assert riesz.data.has_missing_outcome
    _assert_parity(riesz, shipped)
    for fit in riesz.stacks[0]:
        assert np.array_equal(fit.residual_rows, riesz.data.observed)
        assert fit.moment_rows.all()
        _assert_components(fit)
    if estimand is CounterfactualMean:
        _assert_stored_curve(riesz)


# RieszTMLE reads the fitted propensity in its curve, so the parity is with that curve.
@pytest.mark.usefixtures("without_propensity_calibration")
def test_three_arms_with_a_missing_outcome() -> None:
    effect = _study(treatment="A3", outcome="Y3").identify(CounterfactualMean())
    riesz, shipped = _pair(effect, n_folds=4)
    _assert_parity(riesz, shipped)
    _assert_stored_curve(riesz)


def _dose_effect() -> Any:
    study = _study(
        outcome="YD", treatment="D", treatment_kind="continuous", treatment_support=Support(-1, 6)
    )
    return study.identify(
        ModifiedTreatmentPolicy(
            [Shift(0.5, cap=None, name="up"), Shift(-0.5, cap=None, name="down")]
        )
    )


def test_two_shifts_with_a_missing_outcome_are_the_shipped_mtp_fit() -> None:
    """In sample, where the shipped engine fits it (its cross-fitted form is X53 (d))."""
    riesz, shipped = _pair(_dose_effect(), cross_fit=False)
    _assert_parity(riesz, shipped)
    _assert_stored_curve(riesz)
    for fit in riesz.stacks[0]:
        _assert_components(fit)
        # The observation factor reads the assigned dose at the intervention state.
        observation = fit.components[1]
        seen = fit.residual_rows
        assert np.max(np.abs(observation.observed[seen] - observation.intervention[seen, 0])) > 1e-3


def test_a_cross_fitted_policy_with_a_missing_outcome_reads_experimental() -> None:
    """The shipped TMLE refuses this composition (X53 (d)); the Riesz fit runs, unstudied."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        riesz = _dose_effect().estimate(method="riesz_tmle", **ANALYTIC, **LEARNERS, n_folds=4)
    for fit in riesz.stacks[0]:
        _assert_components(fit)
        assert fit.fluctuation.converged
    for estimate in riesz.estimates.values():
        assert estimate.support.label == "experimental"
        assert "No registered study covers this configuration" in estimate.support.reason


def _thin_frame() -> pd.DataFrame:
    """The parity draw with observation ``expit(2 - 5 z)``, ``z`` standardized ``W1``.

    About one row in ten has an observation probability below the default bound of 0.01.
    """
    frame = _frame().copy()
    rng = np.random.default_rng(11)
    z = (frame["W1"] - frame["W1"].mean()) / frame["W1"].std()
    seen = rng.uniform(size=len(frame)) < expit(2.0 - 5.0 * z)
    frame["R"] = seen.astype(float)
    frame["Y"] = np.where(seen, frame["Y"], np.nan)
    return frame


def test_the_components_multiply_to_the_representer_where_the_bound_binds() -> None:
    """Review 2, m5: the product holds where the observation bound replaces the fitted ``pi``.

    The shipped builder bounds ``g`` and ``pi`` separately; a builder that bounded the joint
    ``g pi`` would move the stored representer away from the recorded factors.
    """
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), missingness="R")
    effect = CausalStudy(_thin_frame(), design=design).identify(ATE())
    riesz, _ = _pair(effect, n_folds=5)
    bound = riesz.config.missingness_bound
    raw = np.asarray(riesz.nuisance.missingness, dtype=float)
    assert np.mean(raw < bound) > 0.02
    for fit in riesz.stacks[0]:
        _assert_components(fit)
        observation = fit.components[1]
        assert np.max(observation.intervention[:, 0]) == pytest.approx(1.0 / bound)


def _one_respondent_in_arm_one() -> pd.DataFrame:
    frame = _mar_frame().copy()
    treated = np.flatnonzero((frame["A"] == 1.0) & (frame["R"] == 1.0).to_numpy())
    hidden = treated[1:]
    frame.loc[frame.index[hidden], "R"] = 0.0
    for column in ("Y", "YD", "Y3"):
        frame.loc[frame.index[hidden], column] = np.nan
    return frame


class _NeverFitted(BaseEstimator):
    """A learner whose fit fails the test: the refusal must come first."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted before the refusal")

    def predict(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner predicted before the refusal")

    def predict_proba(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner predicted before the refusal")


@pytest.mark.parametrize("representer", ["analytic", "direct"])
def test_a_cross_fitted_arm_with_one_respondent_is_refused_before_any_learner(
    representer: str,
) -> None:
    """Review 2, m4: the arm-indexed contract's minimum content, checked before learners."""
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), missingness="R")
    effect = CausalStudy(_one_respondent_in_arm_one(), design=design).identify(ATE())
    options: dict[str, Any] = {"outcome_learner": _NeverFitted(), "n_folds": 5}
    if representer == "analytic":
        options |= {
            "representer": AnalyticRepresenter(),
            "treatment_learner": _NeverFitted(),
            "missingness_learner": _NeverFitted(),
        }
    with pytest.raises(DataError, match=r"has 1 respondent\(s\) in arm 1"):
        effect.estimate(method="riesz_tmle", random_state=0, **options)


# ------------------------------------------------------------------ T-GATEAUX, T-REMAINDER


def _law_study() -> CausalStudy:
    return CausalStudy(
        law.frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"),
    )


def _law_fit(estimand: Any, outcome: Any, treatment: Any, missingness: Any) -> RieszResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            _law_study()
            .identify(estimand)
            .estimate(
                method="riesz_tmle",
                **ANALYTIC,
                outcome_learner=outcome,
                treatment_learner=treatment,
                missingness_learner=missingness,
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
        )


@pytest.fixture(scope="module")
def oracle_fit() -> RieszResult:
    dgp = law.DiscreteLaw()
    return _law_fit(ATE(), OracleOutcome(dgp), OracleTreatment(dgp), OracleMissingness(dgp))


def _curves(result: RieszResult, *, plugin: str = "intervention") -> dict[str, np.ndarray]:
    weights = result.data.weights
    out = {}
    for fit in result.stacks[0]:
        state = fit.targeted_plugin if plugin == "intervention" else fit.targeted_observed
        psi = float(np.average(state, weights=weights))
        residual = np.where(fit.residual_rows, fit.residual_source - fit.targeted_observed, 0.0)
        out[fit.member] = weights * (fit.omega_observed * residual + state - psi)
    return out


def test_the_stored_curve_is_the_gateaux_derivative(oracle_fit: RieszResult) -> None:
    assert np.max(np.abs(oracle_fit.fluctuations["mean"].epsilon)) <= 1e-12
    curves = _curves(oracle_fit)
    first = law.first_row_of()
    for name, curve in (
        ("ey0", curves["0"]),
        ("ey1", curves["1"]),
        ("ate", curves["1"] - curves["0"]),
    ):
        np.testing.assert_allclose(curve[first], law.eif(name), rtol=1e-8, atol=1e3 * RIESZ_FLOOR)
    # The mutation: the residual term with its sign flipped.
    fit = next(fit for fit in oracle_fit.stacks[0] if fit.member == "1")
    weights = oracle_fit.data.weights
    psi = float(np.average(fit.targeted_plugin, weights=weights))
    flipped = weights * (fit.targeted_plugin - psi - fit._weighted_residual())
    assert np.max(np.abs(flipped[first] - law.eif("ey1"))) > 1e3 * RIESZ_FLOOR


class _Wrong(BaseEstimator):
    """A nuisance wrong in every cell of the MAR law, indexed ``[w, a]`` or ``[w]``."""

    def __init__(self, table: Any) -> None:
        self.table = table

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Wrong:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def _mean(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        table = np.asarray(self.table)
        if table.ndim == 1:
            return table[np.rint(design[:, 0]).astype(int)]
        # The outcome and missingness designs are (A, W).
        return table[np.rint(design[:, 1]).astype(int), np.rint(design[:, 0]).astype(int)]

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self._mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return self._mean(X)


WRONG_G = np.array([0.55, 0.45, 0.40])
WRONG_PI = np.array([[0.35, 0.45], [0.40, 0.70], [0.75, 0.65]])
WRONG_Q = np.array([[0.30, 0.55], [0.35, 0.65], [0.45, 0.70]])


@pytest.fixture(scope="module")
def wrong_fit() -> RieszResult:
    return _law_fit(ATE(), _Wrong(WRONG_Q), _Wrong(WRONG_G), _Wrong(WRONG_PI))


def _remainder(
    fit: RieszStageFit, arm: int, *, plugin: str = "intervention"
) -> tuple[float, float]:
    first = law.first_row_of()
    probs = np.array([law.PROBS[w, a, k] for w, a, k in law.SUPPORT])
    w_of = np.array([w for w, _, _ in law.SUPPORT])
    a_of = np.array([a for _, a, _ in law.SUPPORT])
    seen = np.array([k != law.UNOBSERVED for _, _, k in law.SUPPORT])
    state = fit.targeted_plugin if plugin == "intervention" else fit.targeted_observed
    psi_star = float(np.mean(state))
    psi_0 = float(law.functional(law.PROBS, f"ey{arm}"))
    residual = np.where(seen, fit.residual_source[first] - fit.targeted_observed[first], 0.0)
    d_star = fit.omega_observed[first] * residual + state[first] - psi_star
    left = psi_star - psi_0 + float(np.sum(probs * d_star))
    g = np.where(arm == 1, law.G_EXACT[w_of], 1.0 - law.G_EXACT[w_of])
    alpha_0 = seen * (a_of == arm) / (g * law.PI_EXACT[w_of, arm])
    q_0 = law.Q_EXACT[w_of, a_of]
    gap = (fit.omega_observed[first] - alpha_0) * (q_0 - fit.targeted_observed[first])
    right = float(np.sum((probs * gap)[seen]))
    return left, right


@pytest.mark.parametrize("arm", [0, 1])
def test_the_stored_arrays_satisfy_the_product_remainder(wrong_fit: RieszResult, arm: int) -> None:
    fit = next(fit for fit in wrong_fit.stacks[0] if fit.member == str(arm))
    assert np.min(np.abs(wrong_fit.fluctuations["mean"].epsilon)) > 1e-4
    left, right = _remainder(fit, arm)
    assert abs(right) > 1e3 * RIESZ_FLOOR
    assert left == pytest.approx(right, rel=1e-12, abs=1e-13)
    # The mutation: the observed-state plug-in.
    left, right = _remainder(fit, arm, plugin="observed")
    assert abs(left - right) > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ T-MASK


def test_unobserved_rows_get_the_plug_in_update_and_no_residual(wrong_fit: RieszResult) -> None:
    unseen = ~np.asarray(wrong_fit.data.observed, dtype=bool)
    assert unseen.sum() > 400
    weights = wrong_fit.data.weights
    for fit in wrong_fit.stacks[0]:
        epsilon = fit.epsilon
        # No residual: the stored representer and the residual term are zero there.
        assert np.all(fit.alpha[unseen] == 0.0)
        assert np.all(fit._weighted_residual()[unseen] == 0.0)
        # The plug-in update, longhand: every column of the group at the member's state.
        moved = expit(logit(fit.initial_plugin) + fit.omega_plugin @ epsilon)
        np.testing.assert_allclose(fit.targeted_plugin, moved, rtol=1e-12)
        assert np.min(np.abs(fit.targeted_plugin - fit.initial_plugin)[unseen]) > 1e-5
        # Mutation: no update on C = 0 moves the estimate.
        frozen = np.where(unseen, fit.initial_plugin, fit.targeted_plugin)
        gap = np.average(frozen, weights=weights) - np.average(fit.targeted_plugin, weights=weights)
        assert abs(gap) > 1e3 * RIESZ_FLOOR


def test_a_score_summed_over_unobserved_rows_moves_epsilon(wrong_fit: RieszResult) -> None:
    """Mutation: the score summed over ``C = 0`` rows read as ``Y = 0`` gives another root."""
    data = wrong_fit.data
    fits = wrong_fit.stacks[0]
    solved = wrong_fit.fluctuations["mean"]
    # The shipped covariate, which is nonzero on C = 0 rows: the mask is the only guard.
    covariate = Submodel(
        np.column_stack(
            [f.components[0].observed * f.components[1].intervention[:, 0] for f in fits]
        ),
        {f.level: f.omega_plugin for f in fits},
        tuple(f.member for f in fits),
        "mean",
        {f.level: f.column for f in fits},
    )
    outcome = np.where(data.observed, fits[0].residual_source, 0.0)
    initial = wrong_fit.nuisance.outcome
    every = solve_stage(
        outcome,
        initial,
        covariate,
        data.weights,
        np.ones(data.n, dtype=bool),
        form="covariate",
        kind="logistic",
        floor=OutcomeFloor.fixed(0.9995),
        max_iter=50,
        tol=1e-10,
    )
    assert np.max(np.abs(every.epsilon - solved.epsilon)) > 1e3 * RIESZ_FLOOR


# ------------------------------------------------------------------ the direct route


def _direct(effect: Any, **kwargs: Any) -> RieszResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.estimate(
            method="riesz_tmle",
            outcome_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=3,
            **kwargs,
        )


@cache
def _direct_ate() -> RieszResult:
    return _direct(_study().identify(ATE()))


def test_a_direct_missing_outcome_fit_fits_no_observation_model() -> None:
    result = _direct_ate()
    assert result.nuisance.missingness is None
    effect = _study().identify(ATE())
    plan = effect.planned_fits(method="riesz_tmle", outcome_learner=LogisticRegression(), n_folds=3)
    assert "missingness_learner" not in {row.role for row in plan.rows}
    seen = np.asarray(result.data.observed, dtype=bool)
    for fit in result.stacks[0]:
        assert [component.name for component in fit.components] == ["direct"]
        # The cell carries C = 1: zero off the observed rows, nonzero at the state there.
        assert np.all(fit.alpha[~seen] == 0.0)
        assert np.all(fit.direct.member(fit.level).alpha[~seen] == 0.0)
        assert np.min(np.abs(fit.alpha_star[~seen])) > 0.0


def test_the_missingness_tilt_refuses_a_direct_fit_with_its_cause() -> None:
    """Review 2, n1: the branch once marked unreachable names the cause and a remedy."""
    from cleverly.exceptions import CapabilityError
    from cleverly.sensitivity.missingness import missingness_tilt

    with pytest.raises(CapabilityError, match="learns the weights without one") as raised:
        missingness_tilt(_direct_ate(), gamma=[0.0, 0.5])
    # An analytic Riesz fit refuses the tilt as well, so the remedy is a TMLE fit.
    assert "method='tmle'" in str(raised.value)


def _longhand_plugins(result: RieszResult) -> dict[float, np.ndarray]:
    """Each arm's targeted plug-in from the stored initial fit, ``epsilon`` and ``alpha_star``."""
    clip = 0.9995
    out = {}
    for fit in result.stacks[0]:
        initial = np.clip(fit.initial_plugin, 1.0 - clip, clip)
        out[fit.level] = expit(logit(initial) + fit.epsilon[fit.column] * fit.alpha_star)
    return out


def test_a_direct_member_is_zero_at_another_arms_state() -> None:
    result = _direct_ate()
    representer = result.nuisance.riesz
    for member in representer.members:
        for state in representer.history.levels:
            if state != member.level:
                assert np.all(member.at[state] == 0.0), (member.level, state)
    for fit in result.stacks[0]:
        others = [column for column in range(fit.omega_plugin.shape[1]) if column != fit.column]
        assert np.all(fit.omega_plugin[:, others] == 0.0)
    # The ATE from the stored arrays, each arm moved by its own coefficient only.
    plugins = _longhand_plugins(result)
    for fit in result.stacks[0]:
        np.testing.assert_allclose(fit.targeted_plugin, plugins[fit.level], rtol=1e-10)
    scale = result.nuisance.scaler.range
    ate = scale * float(np.mean(plugins[1.0] - plugins[0.0]))
    assert result.estimates["ate"].psi == pytest.approx(ate, rel=1e-10)


def test_a_member_nonzero_at_another_arms_state_fails_the_longhand_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation (review 1, M1): every arm's cell read as 1 at every arm's state."""
    monkeypatch.setattr(PointHistory, "cell_at", lambda self, member, state: 1.0)
    result = _direct(_study().identify(ATE()))
    plugins = _longhand_plugins(result)
    gap = max(
        float(np.max(np.abs(fit.targeted_plugin - plugins[fit.level]))) for fit in result.stacks[0]
    )
    assert gap > 1e3 * RIESZ_FLOOR


def test_a_direct_policy_with_a_missing_outcome_reads_experimental() -> None:
    result = _direct(_dose_effect())
    assert result.nuisance.missingness is None
    for estimate in result.estimates.values():
        assert estimate.support.label == "experimental"
        assert "missing outcome" in estimate.support.reason
    arm = _direct_ate().estimates["ate"].support
    assert "missing outcome" not in arm.reason


# ------------------------------------------------------------------ T-DMAP-ROWS


def _saturated_solve(
    columns: np.ndarray, star: np.ndarray, weights: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """The unpenalized population solve ``G rho = M`` over ``rows``, evaluated on every row."""
    gram, moment = moments(columns[rows], star[rows], weights[rows])
    keep = np.diag(gram) > 0.0
    rho = np.zeros(columns.shape[1])
    rho[keep] = np.linalg.solve(gram[np.ix_(keep, keep)], moment[keep])
    return columns @ rho


def test_the_moment_over_every_row_returns_the_missing_outcome_representer() -> None:
    """A MAR stage: the engine's history and cell over ``A`` return ``alpha_0``."""
    result = _law_fit(
        CounterfactualMean(),
        OracleOutcome(law.DiscreteLaw()),
        OracleTreatment(law.DiscreteLaw()),
        OracleMissingness(law.DiscreteLaw()),
    )
    data = result.data
    history = point_history(data, None, {})
    w_col = np.rint(np.asarray(data.covariates)[:, 0]).astype(int)
    levels = np.eye(3)[w_col]
    weights = np.ones(data.n)
    seen = np.asarray(data.observed, dtype=bool)
    a = np.asarray(data.treatment, dtype=float)
    every = np.ones(data.n, dtype=bool)
    for arm in (0.0, 1.0):
        columns = levels * history.cells[arm][:, None]
        star = levels * history.cell_at(arm, arm)
        g = np.where(arm == 1.0, law.G_EXACT[w_col], 1.0 - law.G_EXACT[w_col])
        alpha_0 = seen * (a == arm) / (g * law.PI_EXACT[w_col, int(arm)])
        np.testing.assert_allclose(
            _saturated_solve(columns, star, weights, every), alpha_0, rtol=1e-12, atol=1e-12
        )
        # Over R: 1(A = a) / P(A = a | W, C = 1) on the observed rows, a different function.
        over_r = _saturated_solve(columns, star, weights, seen)
        g_seen = np.array([np.mean(a[seen & (w_col == w)] == arm) for w in range(3)])[w_col]
        np.testing.assert_allclose(over_r[seen & (a == arm)], (1.0 / g_seen)[seen & (a == arm)])
        assert np.max(np.abs(over_r - alpha_0)) > 1e3 * RIESZ_FLOOR
        # Mutation: the cell without its observation indicator puts mass on C = 0.
        dropped = levels * (a == arm)[:, None]
        assert np.max(np.abs(_saturated_solve(dropped, star, weights, every) - alpha_0)) > 1e-2


def test_the_moment_over_the_at_risk_rows_returns_a_censored_node_representer() -> None:
    """``NESTED3`` node 2: over its at-risk rows ``A1 = 1`` the solve returns ``1 / (g2 c2)``."""
    frame = nested_law.nested_frame()
    p = frame["mass"].to_numpy()
    factors = nested_law.node_factors(frame)
    keys = frame[["W", "A1", "L2", "A2"]].to_numpy(dtype=float)
    state_keys = frame.assign(A2=frame.L2)[["W", "A1", "L2", "A2"]].to_numpy(dtype=float)
    cells, codes = np.unique(np.vstack([keys, state_keys]), axis=0, return_inverse=True)
    codes = codes.reshape(-1)
    observed_cell = np.eye(len(cells))[codes[: len(frame)]]
    state_cell = np.eye(len(cells))[codes[len(frame) :]]
    a1, l2, a2 = frame.A1.to_numpy(), frame.L2.to_numpy(), frame.A2.to_numpy()
    follow = ((a2 == l2) & (frame.C2.to_numpy() == 0)).astype(float)
    columns = observed_cell * follow[:, None]
    at_risk = a1 == 1
    residual = at_risk & (follow == 1.0)
    alpha_0 = np.where(residual, 1.0 / (factors["g2"] * factors["c2"]), 0.0)
    solved = _saturated_solve(columns, state_cell, p, at_risk)
    np.testing.assert_allclose(solved[at_risk], alpha_0[at_risk], rtol=1e-10, atol=1e-12)
    # Over the residual rows instead: a constant on the followers.
    over_r = _saturated_solve(columns, state_cell, p, residual)
    assert np.ptp(over_r[residual]) < 1e-10
    assert np.max(np.abs(over_r - alpha_0)[at_risk]) > 1e3 * RIESZ_FLOOR
