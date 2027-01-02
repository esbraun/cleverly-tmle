"""The augmented two-phase TMLE (X7 part A).

The law of :mod:`tests.unit._two_phase_support` is discrete: ``V = (W1, Y)`` is recorded on the
cohort, ``(W2, A)`` on phase two, and the sampling reads the outcome.  T-A1 compares the reported
curve with the Gateaux derivative of the observed-data functional, where the ``C = 0`` rows carry
the nonzero witness ``G_0(V)``.  Every other test reads the fit's own equations, refusals and
dispatch, each with a mutation that the check catches.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from cleverly import CaseControl
from cleverly._summary import vocabulary
from cleverly.estimators import CTMLE, DRTMLE, TMLE, two_phase
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.interventions import Shift, Static
from cleverly.learners import Folds
from tests.unit import _two_phase_support as law

pytestmark = pytest.mark.filterwarnings("ignore")

#: A reported curve may differ from the Gateaux derivative by the estimation error of the
#: fluctuation, the sampling tilt and the cell means at n = 20,000.  Measured: at most 0.037
#: on the C = 0 rows over the cells (0.022 for the plain ATE, whose witness G_0 reaches 0.22).
CURVE_FLOOR_OFF_PHASE = 0.06
#: The same, relative to the largest curve value, over every row (measured at most 0.042).
CURVE_FLOOR_RELATIVE = 0.05
#: A mutation of the augmentation moves the C = 0 rows by at least |G_0|, about 0.22.
MUTATION_FLOOR = 0.15
#: The smallest witness a cell may carry: twice the floor its curve is held to off phase two
#: (|G_0| reaches 0.14 for the ATC, the smallest of the cells).
WITNESS_FLOOR = 2.0 * CURVE_FLOOR_OFF_PHASE


def _oracle(**overrides: Any) -> TMLE:
    return TMLE(
        outcome_learner=law.OracleOutcomeLearner(),
        treatment_learner=law.OracleTreatmentLearner(),
        sampling_learner=law.OracleSamplingLearner(),
        phase_one_learner=law.CellMean(),
        cross_fit=False,
        simultaneous=False,
        random_state=0,
        **{"estimands": ("ate", "ey1", "ey0"), **overrides},
    )


def _glm(**overrides: Any) -> TMLE:
    options: dict[str, Any] = {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "sampling_learner": LogisticRegression(max_iter=1000),
        "phase_one_learner": LinearRegression(),
        "cross_fit": False,
        "random_state": 0,
    }
    options.update(overrides)
    return TMLE(**options)


def _flat() -> LogisticRegression:
    """An unpenalised logistic regression, whose fit does not move with the weight scale."""
    return LogisticRegression(C=np.inf, max_iter=5000)


def _design(**overrides: Any) -> dict[str, Any]:
    return {
        "outcome": "Y",
        "treatment": "A",
        "covariates": ["W1", "W2"],
        "phase_two": "C",
        "phase_one": ["W1", "Y"],
        **overrides,
    }


@functools.cache
def _oracle_frame() -> pd.DataFrame:
    return law.cohort(20_000, 3)


@functools.cache
def _weighted_frame() -> pd.DataFrame:
    """The oracle cohort with the user weight ``u(W)``, recorded on phase two only."""
    frame = _oracle_frame().copy()
    u = law.user_weight(frame["W1"], frame["W2"].fillna(0.0))
    frame["u"] = np.where(frame["C"] == 1.0, u, np.nan)
    return frame


@functools.cache
def _derivatives(estimand: str, weighted: bool = False) -> np.ndarray:
    cache: dict[Any, float] = {}
    return np.array(
        [
            cache.setdefault(point, law.gateaux(estimand, point, weighted=weighted))
            for point in law.row_points(_oracle_frame())
        ]
    )


#: The T-A1 cells beside the plain fit: the frame, the estimator options and fit arguments.
ORACLE_CELLS: dict[str, tuple[Any, dict[str, Any], dict[str, Any]]] = {
    "plain": (_oracle_frame, {}, {}),
    # Review 1, minor 10: the treated and control populations, outside the arm-mean basis.
    "treated": (_oracle_frame, {"estimands": ("att", "atc")}, {}),
    # Review 1, M3: a user weight beside the design, so G regresses (u / u_bar) D_w.
    "weighted": (_weighted_frame, {}, {"weights": "u"}),
    # Review 1, minor 10: the declared target law, read by the known-mechanism path.
    "target_law": (
        lambda: _oracle_frame().assign(
            p1=lambda f: np.where(f["C"] == 1.0, law.propensity(f["W1"], f["W2"]), 0.5),
            p0=lambda f: 1.0 - f["p1"],
        ),
        {},
        {"treatment_probabilities": {0.0: "p0", 1.0: "p1"}, "mechanism_law": "target"},
    ),
}


def _oracle_fit(cell: str = "plain") -> Any:
    frame, options, arguments = ORACLE_CELLS[cell]
    return _oracle(**options).fit(frame(), **_design(**arguments)).single()


@functools.cache
def _cached_oracle_fit(cell: str = "plain") -> Any:
    return _oracle_fit(cell)


@functools.cache
def _glm_fit(cross_fit: bool = False) -> Any:
    frame = law.cohort(2000, 5)
    estimator = _glm(cross_fit=cross_fit, n_folds=3) if cross_fit else _glm()
    return estimator.fit(frame, **_design()).single()


def _assert_refusal(error: CapabilityError, refusal: Any) -> None:
    """``error`` carries ``refusal``, whose sentence a facade may prefix with the operation."""
    assert error.refusal.reason == refusal.reason
    assert error.refusal.roadmap == refusal.roadmap
    assert refusal.condition in error.refusal.condition


def _off_phase(frame: pd.DataFrame) -> np.ndarray:
    return frame["C"].to_numpy() == 0.0


class TestThePropensityCalibration:
    """The calibrated variance propensity moves a cohort fit's interval, never its estimate."""

    @pytest.mark.parametrize("seed", [5, 7])
    def test_a_cross_fitted_estimate_does_not_move(self, seed: int) -> None:
        # The first pass's curves reach the sampling tilt, and so the second pass's weights: a
        # calibrated first pass moves the estimate (by 0.04 standard errors at seed 7).
        frame = law.cohort(2000, seed)
        on, off = (
            _glm(
                cross_fit=True,
                n_folds=3,
                calibrate_propensity=calibrated,
                estimands=("ate", "ey1", "att"),
            )
            .fit(frame, **_design())
            .single()
            for calibrated in (True, False)
        )
        for name in ("ate", "ey1", "att"):
            assert on[name].psi == off[name].psi, name
            # The witness: the second pass still calibrates its variance.
            assert abs(on[name].std_error / off[name].std_error - 1.0) > 1e-4, name
            assert on[name].propensity_calibration is not None, name
            assert off[name].propensity_calibration is None, name


# The Gateaux derivatives are of the curve at the law's own propensity, which the oracle learner
# returns. The calibrated propensity replaces it with sample frequencies, so its curve differs by
# more than these bounds. TestThePropensityCalibration reads the shipped default.
@pytest.mark.usefixtures("without_propensity_calibration")
class TestExactLaw:
    """T-A1: the reported curve is the observed-data EIF, with a witness on C = 0 rows."""

    @pytest.mark.parametrize(
        ("cell", "estimand"),
        [
            ("plain", "ate"),
            ("plain", "ey1"),
            ("treated", "att"),
            ("treated", "atc"),
            ("weighted", "ate"),
            ("weighted", "ey1"),
            ("weighted", "ey0"),
            ("target_law", "ate"),
            ("target_law", "ey0"),
        ],
    )
    def test_the_curve_is_the_gateaux_derivative(self, cell: str, estimand: str) -> None:
        result = _cached_oracle_fit(cell)
        curve = result[estimand].influence_curve
        truth = _derivatives(estimand, weighted=cell == "weighted")
        off = _off_phase(_oracle_frame())
        # The witness: G_0 is far from zero on the rows outside phase two.
        assert np.abs(truth[off]).max() > WITNESS_FLOOR
        assert np.abs(curve - truth)[off].max() < CURVE_FLOOR_OFF_PHASE
        assert np.abs(curve - truth).max() < CURVE_FLOOR_RELATIVE * np.abs(truth).max()

    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param(lambda fit, selected: -fit, id="sign"),
            pytest.param(lambda fit, selected: np.zeros_like(fit), id="dropped"),
            pytest.param(lambda fit, selected: fit * selected[:, None], id="zero_off_phase"),
        ],
    )
    def test_a_mutated_augmentation_fails(
        self, monkeypatch: pytest.MonkeyPatch, mutation: Any
    ) -> None:
        original = two_phase.augmented

        def mutated(estimates: Any, basis: Any, fit: Any, selected: Any, sampling: Any) -> Any:
            return original(estimates, basis, mutation(fit, selected), selected, sampling)

        monkeypatch.setattr(two_phase, "augmented", mutated)
        curve = _oracle_fit()["ate"].influence_curve
        truth = _derivatives("ate")
        off = _off_phase(_oracle_frame())
        assert np.abs(curve - truth)[off].max() > MUTATION_FLOOR

    @pytest.mark.parametrize("estimand", ["ey1", "ey0"])
    def test_a_g_on_the_whole_weight_fails(
        self, monkeypatch: pytest.MonkeyPatch, estimand: str
    ) -> None:
        """Review 1, M3: G must regress (u / u_bar) D_w, so ``_full_data`` divides by pi only.

        Dividing by the whole pass weight ``C u / pi_n`` regresses ``D_w`` instead, which
        breaks the chain rule of plan Section 2.1 (measured 0.19 and 0.20 off phase two).
        """
        u = _weighted_frame()["u"].fillna(1.0).to_numpy()

        def whole_weight(curve: Any, selected: Any, sampling: Any) -> Any:
            factor = np.where(selected, u / sampling, 0.0)
            factor = factor / factor.mean()
            return np.where(selected, curve / np.where(selected, factor, 1.0), 0.0)

        monkeypatch.setattr(two_phase, "_full_data", whole_weight)
        curve = _oracle_fit("weighted")[estimand].influence_curve
        truth = _derivatives(estimand, weighted=True)
        off = _off_phase(_oracle_frame())
        assert np.abs(curve - truth)[off].max() > MUTATION_FLOOR


def _phase_one_sums(result: Any) -> np.ndarray:
    state = result.nuisance.design
    shift = np.where(state.phase_two, 1.0 / state.sampling, 0.0) - 1.0
    free = ~state.certain
    return np.array(
        [
            float(np.mean((shift * state.phase_one_fit[:, j])[free]))
            / max(float(np.std(state.phase_one_fit[:, j])), 1e-12)
            for j in range(state.phase_one_fit.shape[1])
        ]
    )


#: The relative bound on each sampling equation once the tilt has settled (measured 6e-14
#: on the GLM fit; one tilt step leaves 1e-5).
SETTLED = 1e-9


class TestEquations:
    """T-A2: the estimating, sampling and phase-one equations are solved."""

    def test_every_equation_is_solved(self) -> None:
        result = _glm_fit()
        state = result.nuisance.design
        assert result.extra["two_phase"]["bound_share"] == 0.0
        assert np.sum(np.where(state.phase_two, 1.0 / state.sampling, 0.0)) == pytest.approx(
            result.data.n, abs=1e-8
        )
        assert np.all(np.abs(_phase_one_sums(result)) < SETTLED)
        assert all(row.passed for row in result.diagnostics.score_equations().rows)
        ratio = result.ratio("ey1", "ey0")
        assert result["rr"].psi == pytest.approx(ratio.psi, rel=1e-12)
        assert result["rr"].std_error == pytest.approx(ratio.std_error, rel=1e-9)

    def test_case_cohort_tilts_only_the_selected_columns(self) -> None:
        frame = law.case_cohort(2000, 9)
        result = (
            _glm().fit(frame, **_design(phase_one=["W1", "Y", "case"], certain="case")).single()
        )
        record = result.extra["two_phase"]
        assert record["tilt_rank"] < record["basis_rank"] + 1
        assert np.all(np.abs(_phase_one_sums(result)) < SETTLED)

    @pytest.mark.parametrize("steps", [0, 1])
    def test_a_short_tilt_leaves_the_phase_one_sums(
        self, monkeypatch: pytest.MonkeyPatch, steps: int
    ) -> None:
        if steps == 0:
            original = two_phase.sampling_tilt

            def skipped(
                selected: Any, initial: Any, fit: Any, free: Any, lower: Any, sigma: Any
            ) -> Any:
                _, record = original(selected, initial, fit, free, lower, sigma * 1e12)
                return initial, record

            monkeypatch.setattr(two_phase, "sampling_tilt", skipped)
        else:
            monkeypatch.setattr(two_phase, "MAX_TILT_STEPS", 1)
        frame = law.cohort(2000, 5)
        result = _glm().fit(frame, **_design()).single()
        assert np.max(np.abs(_phase_one_sums(result))) > 100 * SETTLED

    def test_an_unsolved_tilt_is_a_recordable_data_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tilt that does not solve is a numerical failure on the sample, not a refusal.

        A study records a ``DataError`` against its arm and goes on; a ``CapabilityError``
        stops it.  The GLM's own fit already solves the equations, so the witness scales each
        equation's tolerance down by 1e20, below what floating point reaches.
        """
        from cleverly.validation._failures import recordable

        original = two_phase.sampling_tilt

        def strict(selected: Any, initial: Any, fit: Any, free: Any, lower: Any, sigma: Any) -> Any:
            return original(selected, initial, fit, free, lower, sigma * 1e-20)

        monkeypatch.setattr(two_phase, "sampling_tilt", strict)
        with pytest.raises(DataError, match="did not solve its score equations in 200") as caught:
            _glm().fit(law.cohort(2000, 5), **_design())
        assert not isinstance(caught.value, CapabilityError)
        assert recordable(caught.value)
        # No row of this law is clipped, so the message names no clipped rows (review 4, m1).
        assert "lower sampling bound" not in str(caught.value)


class TestReductions:
    """T-A3: a constant design reduces to the complete-case fit, a full one to the TMLE."""

    def test_constant_probability_and_empty_v_is_the_complete_case_fit(self) -> None:
        rng = np.random.default_rng(4)
        full = law.population(3000, 4)
        c = rng.binomial(1, 0.4, len(full)).astype(float)
        frame = full.assign(
            W2=np.where(c == 1.0, full["W2"], np.nan),
            A=np.where(c == 1.0, full["A"], np.nan),
            C=c,
            pi=0.4,
        )
        result = (
            _glm(simultaneous=False, outcome_learner=_flat(), treatment_learner=_flat())
            .fit(frame, **_design(phase_one=[], sampling_probability="pi"))
            .single()
        )
        complete = (
            TMLE(
                outcome_learner=_flat(),
                treatment_learner=_flat(),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
            .fit(full[c == 1.0], outcome="Y", treatment="A", covariates=["W1", "W2"])
            .single()
        )
        n, kept = len(frame), int(c.sum())
        for name in ("ate", "ey1", "ey0"):
            assert result[name].psi == pytest.approx(complete[name].psi, abs=1e-8)
            # The cohort curve averages over n rows, the complete-case one over the kept rows.
            expected = complete[name].variance * (kept - 1) / kept * n / (n - 1)
            assert result[name].variance == pytest.approx(expected, rel=1e-3)

    def test_every_row_certain_is_the_ordinary_fit(self) -> None:
        full = law.population(1500, 6)
        frame = full.assign(C=1.0)
        result = (
            _glm(simultaneous=False, outcome_learner=_flat(), treatment_learner=_flat())
            .fit(frame, **_design(certain="C", phase_one=["W1", "Y", "C"]))
            .single()
        )
        ordinary = (
            TMLE(
                outcome_learner=_flat(),
                treatment_learner=_flat(),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
            .fit(full, outcome="Y", treatment="A", covariates=["W1", "W2"])
            .single()
        )
        for name in ("ate", "ey1", "rr"):
            assert result[name].psi == pytest.approx(ordinary[name].psi, abs=1e-10)
            assert result[name].std_error == pytest.approx(ordinary[name].std_error, rel=1e-8)


def _refusing(**overrides: Any) -> TMLE:
    options: dict[str, Any] = {
        "outcome_learner": law.NoLearner(),
        "treatment_learner": law.NoLearner(),
        "sampling_learner": law.NoLearner(),
        "phase_one_learner": law.NoLearner(),
        "cross_fit": False,
        "random_state": 0,
    }
    options.update(overrides)
    return TMLE(**options)


def _refusal_frame() -> pd.DataFrame:
    """A small cohort with every column a refusal case reads.

    ``p0`` and ``p1`` declare a mechanism, ``one`` a sampling probability at its bound,
    ``half`` one below 1 on the certain rows ``sure``, ``D`` a phase-two dose and ``A3`` a
    three-level phase-two treatment.
    """
    frame = law.cohort(400, 1)
    selected = frame["C"].to_numpy() == 1.0
    rng = np.random.default_rng(0)
    frame["p0"], frame["p1"], frame["one"], frame["half"] = 0.5, 0.5, 1.0, 0.5
    frame["sure"] = (selected & (frame["Y"].to_numpy() == 1.0)).astype(float)
    frame["D"] = np.where(selected, rng.normal(size=len(frame)), np.nan)
    frame["A3"] = np.where(selected, rng.integers(0, 3, len(frame)).astype(float), np.nan)
    return frame


def _joint_policies() -> list[Any]:
    from cleverly.interventions import JointPolicy

    return [
        JointPolicy("natural", components={}, policy_kind="known"),
        JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known"),
    ]


#: The fit arguments of a vector treatment, a binary arm beside a phase-two dose.
VECTOR = {"treatment": ["A", "D"], "continuous_treatment": ["D"]}


#: Each refusal of Section 1 that the declaration decides: the estimator, the fit's
#: arguments, and the refusal it raises.
REFUSALS: dict[str, tuple[Any, dict[str, Any], Any]] = {
    "cluster": (lambda: _refusing(), {"id": "W1"}, two_phase.CLUSTER_REFUSAL),
    "drtmle": (
        lambda: DRTMLE(
            outcome_learner=law.NoLearner(),
            treatment_learner=law.NoLearner(),
            cross_fit=False,
            random_state=0,
        ),
        {},
        two_phase.ESTIMATOR_REFUSAL,
    ),
    "ctmle": (
        lambda: CTMLE(
            outcome_learner=law.NoLearner(),
            treatment_learner=law.NoLearner(),
            cross_fit=False,
            random_state=0,
        ),
        {},
        two_phase.ESTIMATOR_REFUSAL,
    ),
    "cv_evaluation": (
        lambda: _refusing(cv_evaluation=True, cross_fit=True),
        {},
        two_phase.OPTION_REFUSAL,
    ),
    "repeats": (lambda: _refusing(repeats=2, cross_fit=True), {}, two_phase.OPTION_REFUSAL),
    "strata": (lambda: _refusing(), {"strata": ["W1"]}, two_phase.OPTION_REFUSAL),
    "bootstrap": (lambda: _refusing(n_bootstrap=20), {}, two_phase.BOOTSTRAP_REFUSAL),
    "delta": (lambda: _refusing(), {"delta": "C"}, two_phase.SECOND_COARSENING_REFUSAL),
    "sample_law": (
        lambda: _refusing(),
        {"treatment_probabilities": {0.0: "p0", 1.0: "p1"}, "mechanism_law": "sample"},
        two_phase.SAMPLE_LAW_REFUSAL,
    ),
    "sample_weight": (
        lambda: _refusing(outcome_learner=law.NoWeights()),
        {},
        two_phase.SAMPLE_WEIGHT_REFUSAL,
    ),
    "declared_one": (
        lambda: _refusing(),
        {"sampling_probability": "one"},
        # X151-F13: its own text, which names certain=; nothing was fitted.
        two_phase.DECLARED_ONE_REFUSAL,
    ),
    # Review 1, minor 6: a declared probability below 1 on a row declared certain.
    "certain_below_one": (
        lambda: _refusing(),
        {"sampling_probability": "half", "certain": "sure", "phase_one": ["W1", "Y", "sure"]},
        two_phase.CERTAIN_PROBABILITY_REFUSAL,
    ),
    # Review 1, M4: the fold-targeted and weight-targeted fluctuations.
    "fold_targeting": (
        lambda: _refusing(targeting_scheme="fold", cross_fit=True),
        {},
        two_phase.TARGETING_REFUSAL,
    ),
    "target_weights": (
        lambda: _refusing(target_weights=True),
        {},
        two_phase.TARGETING_REFUSAL,
    ),
    # Review 1, minor 7: each composition gets the refusal that describes it.
    "regimes": (
        lambda: _refusing(interventions=[Static(0, name="never"), Static(1, name="always")]),
        {},
        two_phase.REGIME_REFUSAL,
    ),
    "vector_density": (
        lambda: _refusing(policies=_joint_policies(), ratio="density"),
        VECTOR,
        two_phase.VECTOR_REFUSAL,
    ),
    "vector_classifier": (
        lambda: _refusing(policies=_joint_policies(), ratio="classifier"),
        VECTOR,
        two_phase.CLASSIFIER_REFUSAL,
    ),
    # X151-F8: a classifier in the regression slot of the phase-one curves.
    "phase_one_classifier": (
        lambda: _refusing(phase_one_learner=LogisticRegression()),
        {},
        two_phase.PHASE_ONE_CLASSIFIER_REFUSAL,
    ),
    # Review 1, minor 8: a policy on a discrete multi-valued treatment, classifier route.
    "discrete_classifier": (
        lambda: _refusing(policies=[Shift(1.0, cap=2.0)], ratio="classifier"),
        {"treatment": "A3", "treatment_kind": "discrete"},
        two_phase.CLASSIFIER_REFUSAL,
    ),
}


class TestRefusals:
    """T-A5: each refusal, with its code, before any learner."""

    @pytest.mark.parametrize("case", sorted(REFUSALS))
    def test_refused_before_any_learner(self, case: str) -> None:
        build, arguments, refusal = REFUSALS[case]
        frame = _refusal_frame()
        with pytest.raises(CapabilityError) as caught:
            build().fit(frame, **_design(**arguments))
        assert caught.value.refusal == refusal
        if refusal.reason == RefusalReason.IMPLEMENTATION_GAP:
            assert refusal.roadmap == "X7"

    def test_the_targeting_refusal_names_its_remedy(self) -> None:
        """Review 2, nit 2: the alternative names the pooled, unweighted targeting."""
        alternative = two_phase.TARGETING_REFUSAL.alternative
        assert "targeting_scheme='pooled'" in alternative
        assert "target_weights=False" in alternative

    def test_a_declared_one_is_not_called_fitted(self) -> None:
        """X151-F13: the declared route's text names ``certain=``, the fitted one's does not."""
        declared = two_phase.DECLARED_ONE_REFUSAL.condition
        assert "declared sampling probability is 1" in declared
        assert "certain=" in declared
        assert "fitted" not in declared
        assert "fitted" in two_phase.UPPER_BOUND_REFUSAL.condition

    def test_a_fitted_probability_at_one_is_refused(self) -> None:
        class AtOne(law.OracleSamplingLearner):
            def predict_proba(self, X: Any) -> Any:
                return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

        with pytest.raises(CapabilityError) as caught:
            _glm(sampling_learner=AtOne()).fit(law.cohort(400, 1), **_design())
        assert caught.value.refusal == two_phase.UPPER_BOUND_REFUSAL


class TestDeclaredBounds:
    """X151-F13: the bounds still move a declared probability, and the fit now says so."""

    @staticmethod
    def _frame() -> tuple[pd.DataFrame, int]:
        frame = law.cohort(600, 2)
        pi = law.sampling(frame["W1"], frame["Y"])
        low = (frame["W1"].to_numpy() == 0) & (frame["Y"].to_numpy() == 0)
        # 0.1 * expit(-1.2) = 0.023, below the default bound 5 / (sqrt(600) log 600) = 0.0319.
        frame["pi"] = np.where(low, 0.1 * pi, pi)
        return frame, int(low.sum())

    def test_a_declared_value_below_the_bound_warns_and_is_counted(self) -> None:
        from cleverly.exceptions import PositivityWarning

        frame, moved = self._frame()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _glm().fit(frame, **_design(sampling_probability="pi")).single()
        messages = [str(w.message) for w in caught if w.category is PositivityWarning]
        named = [m for m in messages if "'pi'" in m and "sampling_bounds=" in m]
        assert len(named) == 1
        assert named[0].startswith(f"{moved} of 600 rows")
        assert "lower bound 0.03191 " in named[0]
        assert result.extra["two_phase"]["declared_moved"] == moved
        assert any("'pi'" in w.message for w in result.fit_warnings)

    def test_rows_declared_certain_are_not_counted(self) -> None:
        """A certain row carries pi = 1, above the upper bound, and is never moved.

        Dropping ``free &`` from the mask counts the certain rows and fails here.
        """
        frame, moved = self._frame()
        sure = (frame["C"].to_numpy() == 1.0) & (frame["W1"].to_numpy() == 1)
        frame["sure"] = sure.astype(float)
        frame["pi"] = np.where(sure, 1.0, frame["pi"])
        low = int(np.count_nonzero(~sure & (frame["pi"].to_numpy() < 0.0319)))
        assert sure.any() and low == moved
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = (
                _glm()
                .fit(
                    frame,
                    **_design(
                        sampling_probability="pi", certain="sure", phase_one=["W1", "Y", "sure"]
                    ),
                )
                .single()
            )
        assert result.extra["two_phase"]["declared_moved"] == low
        named = [str(w.message) for w in caught if "sampling_bounds=" in str(w.message)]
        assert named == [m for m in named if m.startswith(f"{low} of {600 - int(sure.sum())} ")]
        assert len(named) == 1

    def test_a_declared_value_just_below_one_gives_no_bound_advice(self) -> None:
        """Only the fixed upper bound 1 - 1e-6 moves it, which sampling_bounds= cannot change."""
        frame, _ = self._frame()
        frame["pi"] = np.where(frame["Y"].to_numpy() == 1, 1.0 - 1e-7, 0.5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _glm().fit(frame, **_design(sampling_probability="pi")).single()
        assert not [w for w in caught if "sampling_bounds=" in str(w.message)]
        assert result.extra["two_phase"]["declared_moved"] == 0

    def test_a_bound_below_every_declared_value_is_silent(self) -> None:
        """The deliberate control: the warning reads the declared values, not the route."""
        frame, _ = self._frame()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = (
                _glm(sampling_bounds=0.01).fit(frame, **_design(sampling_probability="pi")).single()
            )
        assert not [w for w in caught if "sampling_bounds=" in str(w.message)]
        assert result.extra["two_phase"]["declared_moved"] == 0


class TestData:
    """T-A6: the phase-two columns may be missing off phase two, nowhere else."""

    def test_phase_two_columns_missing_off_phase_two_fit(self) -> None:
        result = _glm_fit()
        assert np.isfinite(result["ate"].psi)

    def test_a_sampling_probability_stored_as_text_is_refused(self) -> None:
        """X151-F7: every value parses, so without the check it would fit as numbers."""
        frame = _refusal_frame().assign(half=lambda f: f["half"].astype(str))
        with pytest.raises(DataError, match="column 'half' is read as numbers"):
            _refusing().fit(frame, **_design(sampling_probability="half"))

    def test_a_missing_phase_one_value_is_refused(self) -> None:
        frame = law.cohort(400, 1)
        frame.loc[0, "W1"] = np.nan
        with pytest.raises(DataError, match="phase-one column 'W1' has missing values"):
            _refusing().fit(frame, **_design())

    def test_a_missing_phase_two_value_on_phase_two_is_refused(self) -> None:
        frame = law.cohort(400, 1)
        row = int(np.flatnonzero(frame["C"].to_numpy() == 1.0)[0])
        frame.loc[row, "W2"] = np.nan
        with pytest.raises(DataError, match="missing values on phase-two rows"):
            _refusing().fit(frame, **_design())

    def test_a_certain_row_outside_phase_two_is_refused(self) -> None:
        frame = law.cohort(400, 1)
        frame["sure"] = (frame["Y"] == 1.0).astype(float)
        with pytest.raises(DataError, match="a unit sampled with certainty is in phase two"):
            _refusing().fit(frame, **_design(certain="sure", phase_one=["W1", "Y", "sure"]))


#: The shipped fill, before any test swaps it.
_SHIPPED_FILL = two_phase._fill_value


def _far_fill(values: np.ndarray, numeric: bool) -> Any:
    """A fill that any learner fitted on every row would read.

    A numeric column with more than two values takes ``max + 10 * range``, outside the
    recorded range, so a scaler, a bin edge or a split moves.  A binary column, such as the
    treatment, takes the recorded value that the shipped fill does not, so it stays a declared
    arm.  A categorical column takes its last level.
    """
    if not numeric:
        return sorted(values.tolist(), key=str)[-1]
    recorded = np.unique(np.asarray(values, dtype=float))
    if recorded.size > 2:
        return float(recorded.max() + 10.0 * (recorded.max() - recorded.min()))
    shipped = _SHIPPED_FILL(values, numeric)
    return float(next(value for value in recorded[::-1] if value != shipped))


def _readers(result: Any) -> dict[str, Any]:
    """What a user reads beyond the estimates: warnings, validation, summary, truncation."""
    validation = result.validate()
    truncation = result.diagnostics.truncation_curve().to_frame()
    truncation["caution_counts"] = truncation["caution_counts"].map(json.loads)
    return {
        "warnings": [(record.category, str(record.message)) for record in result.fit_warnings],
        "validate": [(item.name, item.status, item.detail) for item in validation.items],
        "summary": str(result.summary(detail="full")),
        "truncation": truncation.to_dict(),
    }


def _dose_reports(result: Any) -> dict[str, Any]:
    """:func:`_reports` for a policy fit on a dose, whose support row is the policy support."""
    diagnostics = result.diagnostics
    return {
        "estimates": {name: (e.psi, e.variance) for name, e in result.estimates.items()},
        "curves": {name: e.influence_curve for name, e in result.estimates.items()},
        "support": {
            name: dataclasses.asdict(report) for name, report in diagnostics.support().items()
        },
        "nuisance": [(model.name, model.metrics) for model in diagnostics.nuisance_models().models],
        "scores": [(row.name, row.score) for row in diagnostics.score_equations().rows],
        "influence": diagnostics.influence().to_frame().to_dict(),
        "warnings": [(record.category, str(record.message)) for record in result.fit_warnings],
        "summary": str(result.summary(detail="full")),
        "plots": {name: _drawn(name, result) for name in ("forest", "influence")},
    }


def _reports(result: Any) -> dict[str, Any]:
    diagnostics = result.diagnostics
    positivity = diagnostics.support()
    nuisance = diagnostics.nuisance_models()
    return {
        "estimates": {name: (e.psi, e.variance) for name, e in result.estimates.items()},
        "curves": {name: e.influence_curve for name, e in result.estimates.items()},
        "bands": None if result.simultaneous is None else result.simultaneous.bands,
        "positivity": dataclasses.asdict(positivity),
        "nuisance": [(model.name, model.metrics) for model in nuisance.models],
        "nuisance_predictions": _predictions(result),
        "scores": [(row.name, row.score) for row in diagnostics.score_equations().rows],
        "influence": diagnostics.influence().to_frame().to_dict(),
        "plots": {name: _drawn(name, result) for name in FILL_PLOTS},
        **_readers(result),
    }


def _predictions(result: Any) -> dict[str, np.ndarray]:
    """The second pass's propensity and outcome predictions on the phase-two rows."""
    selected = result.nuisance.design.phase_two
    outcome = result.nuisance.outcome
    return {
        "propensity": np.asarray(result.nuisance.propensity.values)[selected],
        "outcome_observed": np.asarray(outcome.observed)[selected],
        **{
            f"outcome_{level}": np.asarray(values)[selected]
            for level, values in outcome.arms.items()
        },
    }


#: The plots the matrix draws on a two-phase fit (tests/unit/test_plotting_result_matrix.py).
FILL_PLOTS = ("forest", "curve", "influence", "overlap", "balance", "calibration")


def _drawn(name: str, result: Any) -> list[Any]:
    """Every line's and collection's coordinates and every tick label, panel by panel."""
    import matplotlib.pyplot as plt

    from cleverly import plotting

    figure = getattr(plotting, name)(result)
    arrays: list[Any] = []
    for axis in figure.axes:
        arrays.extend(np.asarray(line.get_xydata()) for line in axis.lines)
        for item in axis.collections:
            segments = getattr(item, "get_segments", None)
            drawn = segments() if segments is not None else item.get_offsets()
            arrays.append([np.asarray(piece) for piece in drawn])
        arrays.append([label.get_text() for label in axis.get_yticklabels()])
    plt.close(figure)
    return arrays


def _assert_same(left: Any, right: Any) -> None:
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            if key == "count" and "code" in left and left[key] is not None:
                assert right[key] == pytest.approx(left[key], rel=1e-12, abs=0)
            else:
                _assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_same(a, b)
    elif isinstance(left, (float, np.floating, np.ndarray)):
        np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12, equal_nan=True)
    else:
        assert left == right


FILL_LEARNERS: dict[str, dict[str, Any]] = {
    "glm": {},
    "booster": {
        "outcome_learner": HistGradientBoostingClassifier(max_iter=20, random_state=0),
        "treatment_learner": HistGradientBoostingClassifier(max_iter=20, random_state=0),
        "phase_one_learner": HistGradientBoostingRegressor(max_iter=20, random_state=0),
    },
}


class TestFillInvariance:
    """T-A7: the fill values of the C = 0 rows reach no estimate, curve or diagnostic.

    The law's phase-two covariate is continuous and the second fill is outside its range, so a
    learner handed every row (``train = recorded`` in ``fit_nuisances``) moves the booster's
    and the default library's fits, and a reader of the propensity on every row (the
    positivity warning, the truncated fraction, the group score load) moves its report.
    """

    @pytest.mark.parametrize("learners", sorted(FILL_LEARNERS))
    def test_two_fills_agree(self, monkeypatch: pytest.MonkeyPatch, learners: str) -> None:
        frame = law.mixed_cohort(1200, 8)
        options = {"cross_fit": True, "n_folds": 3, **FILL_LEARNERS[learners]}
        first = _reports(_glm(**options).fit(frame, **_design()).single())
        monkeypatch.setattr(two_phase, "_fill_value", _far_fill)
        second = _reports(_glm(**options).fit(frame, **_design()).single())
        _assert_same(first, second)

    def test_the_default_library(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The default library scales, stacks and splits on the rows it is given (review 2, N1).

        In sample, so the two fits cost about 40 seconds rather than two minutes; the Super
        Learner's own inner folds still see only the rows the fit hands it.
        """
        frame = law.mixed_cohort(300, 8)

        def fit() -> Any:
            return TMLE(cross_fit=False, random_state=0).fit(frame, **_design()).single()

        first = _reports(fit())
        monkeypatch.setattr(two_phase, "_fill_value", _far_fill)
        _assert_same(first, _reports(fit()))

    @pytest.mark.parametrize("ratio", ["density", "classifier"])
    @pytest.mark.parametrize("cross_fit", [False, True])
    def test_the_dose_routes(
        self, monkeypatch: pytest.MonkeyPatch, ratio: str, cross_fit: bool
    ) -> None:
        """The S1 shift family: the binned density route and the masked classifier route."""
        frame = law.dose_cohort(900, 4)
        options: dict[str, Any] = {"policies": [Shift(0.5, cap=None)], "ratio": ratio}
        if ratio == "density":
            options["density_bins"] = 8

        def fit() -> Any:
            return _glm(cross_fit=cross_fit, n_folds=3, **options).fit(frame, **_design()).single()

        first = _dose_reports(fit())
        monkeypatch.setattr(two_phase, "_fill_value", _far_fill)
        _assert_same(first, _dose_reports(fit()))

    def test_one_positivity_warning(self) -> None:
        """The warning reads the second pass, whose mechanism the curves use, and only it."""
        from cleverly.exceptions import PositivityWarning

        frame = law.mixed_cohort(1200, 8)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            result = _glm(g_bounds=(0.4, 0.6)).fit(frame, **_design()).single()
        # The result's record keeps one of each message, so count what the fit emitted.
        caught = [item for item in emitted if issubclass(item.category, PositivityWarning)]
        assert len(caught) == 1
        units = result.nuisance.propensity.truncate(result.config.g_bounds).units
        share = float(np.mean(units[result.nuisance.design.phase_two]))
        assert f"{share:.1%}" in str(caught[0].message)

    def test_the_fill_is_a_witness(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An ordinary fit at the same weights reads the fill, so the check above has teeth."""
        frame = law.cohort(1200, 8)
        result = _glm(cross_fit=True, n_folds=3).fit(frame, **_design()).single()
        data = result.data
        weights = np.asarray(data.weights, dtype=float)
        filled = []
        for fill in (0.0, 7.0):
            plain = frame.assign(W2=frame["W2"].fillna(fill), A=frame["A"].fillna(0.0), w=weights)
            fit = (
                TMLE(
                    outcome_learner=KNeighborsClassifier(5),
                    treatment_learner=LogisticRegression(max_iter=1000),
                    cross_fit=False,
                    simultaneous=False,
                    random_state=0,
                )
                .fit(plain, outcome="Y", treatment="A", covariates=["W1", "W2"], weights="w")
                .single()
            )
            filled.append(fit.diagnostics.support().propensity_quantiles)
        assert filled[0] != filled[1]


def _captured_fit(
    monkeypatch: pytest.MonkeyPatch, frame: pd.DataFrame, estimator: TMLE, **arguments: Any
) -> tuple[Any, dict[str, Any]]:
    """The two-phase fit and its second pass's own report, before the augmentation."""
    captured: dict[str, Any] = {}
    original = two_phase.augmented

    def capture(estimates: Any, basis: Any, fit: Any, selected: Any, sampling: Any) -> Any:
        captured.update(estimates)
        return original(estimates, basis, fit, selected, sampling)

    monkeypatch.setattr(two_phase, "augmented", capture)
    result = estimator.fit(frame, **_design(**arguments)).single()
    monkeypatch.undo()
    return result, captured


def _identity_estimator(cross_fit: bool, **options: Any) -> TMLE:
    return TMLE(
        outcome_learner=_flat(),
        treatment_learner=_flat(),
        sampling_learner=_flat(),
        phase_one_learner=LinearRegression(),
        cross_fit=cross_fit,
        n_folds=3,
        random_state=0,
        simultaneous=False,
        g_bounds=(0.01, 0.99),
        **options,
    )


def _families() -> dict[str, tuple[Any, dict[str, Any], dict[str, Any]]]:
    """Each admitted family: its cohort, its estimator options and its fit arguments."""
    binary = law.cohort(1500, 3)
    binary["u"] = 1.0 + 0.3 * binary["W1"] + 0.4 * binary["Y"]
    p1 = np.where(binary["C"] == 1.0, law.propensity(binary["W1"], binary["W2"]), 0.5)
    binary["p0"], binary["p1"] = 1.0 - p1, p1
    dose = law.dose_cohort(1500, 4)
    shift = [Shift(0.5, cap=None)]
    return {
        "arms_and_contrasts": (binary, {}, {}),
        "user_weights": (binary, {}, {"weights": "u"}),
        "declared_target_law": (
            binary,
            {},
            {"treatment_probabilities": {0.0: "p0", 1.0: "p1"}, "mechanism_law": "target"},
        ),
        "shift_density": (dose, {"policies": shift, "density_bins": 8}, {}),
        "shift_classifier": (dose, {"policies": shift, "ratio": "classifier"}, {}),
    }


class TestCurveIdentity:
    """T-A4: on phase two, each pass's IC / w is the curve of the tilted-law fit.

    The tilted-law fit is the ordinary weighted TMLE on the phase-two rows alone at weights
    ``u / pi*``, with the cohort's folds restricted.  Its curve is the weighted EIF of the
    tilted law, which the Gateaux tests of the weighted fit check from the definition
    (``test_weighted_estimand.py``, ``test_influence_gateaux_shift.py``); here each family's
    recovered curve must be that curve, row by row.
    """

    @pytest.mark.parametrize("cross_fit", [False, True])
    @pytest.mark.parametrize("family", sorted(_families()))
    def test_recovered_curve(
        self, monkeypatch: pytest.MonkeyPatch, family: str, cross_fit: bool
    ) -> None:
        frame, options, arguments = _families()[family]
        result, second = _captured_fit(
            monkeypatch, frame, _identity_estimator(cross_fit, **options), **arguments
        )
        state = result.nuisance.design
        selected = state.phase_two
        user = frame["u"].to_numpy()[selected] if "weights" in arguments else 1.0
        alone = self._alone(result, frame, options, arguments, user / state.sampling[selected])
        weights = np.asarray(result.data.weights, dtype=float)[selected]
        alone_weights = np.asarray(alone.data.weights, dtype=float)
        assert second
        for name, estimate in second.items():
            recovered = np.asarray(estimate.influence_curve)[selected] / weights
            tilted = np.asarray(alone[name].influence_curve) / alone_weights
            assert estimate.psi == pytest.approx(alone[name].psi, abs=1e-9)
            np.testing.assert_allclose(recovered, tilted, atol=1e-8 * np.abs(tilted).max())
        # Mutation: the tilted-law fit at the untilted pi_n is another law.
        other = self._alone(result, frame, options, arguments, user / state.initial[selected])
        name = next(iter(second))
        assert abs(other[name].psi - second[name].psi) > 1e-6

    @staticmethod
    def _alone(
        result: Any,
        frame: pd.DataFrame,
        options: dict[str, Any],
        arguments: dict[str, Any],
        weights: np.ndarray,
    ) -> Any:
        state = result.nuisance.design
        kept = frame[state.phase_two].assign(w_=weights)
        cross_fit = not result.nuisance.folds.is_single
        estimator = _identity_estimator(cross_fit, **options)
        if cross_fit:
            assignment = np.asarray(result.nuisance.folds.assignment)[state.phase_two]
            estimator._frozen_folds = (Folds(assignment, result.nuisance.folds.n_folds),)
        rest = {key: value for key, value in arguments.items() if key != "weights"}
        return estimator.fit(
            kept, outcome="Y", treatment="A", covariates=["W1", "W2"], weights="w_", **rest
        ).single()


#: The booster's gradients and hessians scale with the weights, which the cohort normalises
#: over n rows and the phase-two fit over its own, so its predictions agree to rounding
#: (measured 5e-9).  Handing the learners every row moves them by about 1e-3.
BOOSTER_ROUNDING = 1e-6


class TestDeletion:
    """T-A7b: the second pass equals the same fit on the phase-two rows alone."""

    def test_phase_two_rows_alone(self) -> None:
        frame = law.cohort(1500, 12)
        result = (
            _glm(simultaneous=False, outcome_learner=_flat(), treatment_learner=_flat())
            .fit(frame, **_design())
            .single()
        )
        state = result.nuisance.design
        kept = frame[state.phase_two].assign(w=1.0 / state.sampling[state.phase_two])
        alone = (
            TMLE(
                outcome_learner=_flat(),
                treatment_learner=_flat(),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
            .fit(kept, outcome="Y", treatment="A", covariates=["W1", "W2"], weights="w")
            .single()
        )
        for name in ("ate", "att", "atc", "ey1", "ey0", "rr", "or"):
            assert result[name].psi == pytest.approx(alone[name].psi, abs=1e-9)
        assert result.diagnostics.support().n == len(kept)

    def test_the_nuisance_predictions(self) -> None:
        """A booster bins and splits on every row it is given, so it sees a row it is handed.

        On the continuous ``W2`` the second pass's propensity and outcome predictions equal the
        same booster fitted on the phase-two rows alone.  Handing the learners every row
        (``train = recorded`` in ``fit_nuisances``) moves them.
        """
        frame = law.mixed_cohort(1200, 12)
        boosters = FILL_LEARNERS["booster"]
        result = _glm(simultaneous=False, **boosters).fit(frame, **_design()).single()
        state = result.nuisance.design
        kept = frame[state.phase_two].assign(w=1.0 / state.sampling[state.phase_two])
        alone = (
            TMLE(
                outcome_learner=boosters["outcome_learner"],
                treatment_learner=boosters["treatment_learner"],
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
            .fit(kept, outcome="Y", treatment="A", covariates=["W1", "W2"], weights="w")
            .single()
        )
        ours = _predictions(result)
        theirs = {
            "propensity": np.asarray(alone.nuisance.propensity.values),
            "outcome_observed": np.asarray(alone.nuisance.outcome.observed),
            **{
                f"outcome_{level}": np.asarray(values)
                for level, values in alone.nuisance.outcome.arms.items()
            },
        }
        assert ours.keys() == theirs.keys()
        for name, values in ours.items():
            np.testing.assert_allclose(values, theirs[name], rtol=0.0, atol=BOOSTER_ROUNDING)
        assert result["ate"].psi == pytest.approx(alone["ate"].psi, abs=BOOSTER_ROUNDING)


class TestCertainty:
    """T-A8: the certainty stratum is outside the sampling model and the tilt."""

    def test_case_cohort(self) -> None:
        frame = law.case_cohort(2000, 9)
        result = (
            _glm().fit(frame, **_design(phase_one=["W1", "Y", "case"], certain="case")).single()
        )
        state = result.nuisance.design
        cases = frame["Y"].to_numpy() == 1.0
        assert np.all(state.initial[cases] == 1.0)
        assert np.all(state.sampling[cases] == 1.0)
        assert np.all((state.initial[~cases] > 0.0) & (state.initial[~cases] < 1.0))
        assert result.extra["two_phase"]["n_certain"] == int(cases.sum())
        # No G term on the certain rows: the reported curve is the second pass's curve,
        # (C / pi*) D, which a refit with G zeroed reproduces there.
        original = two_phase.augmented
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                two_phase,
                "augmented",
                lambda e, b, fit, s, p: original(e, b, np.zeros_like(fit), s, p),
            )
            bare = (
                _glm().fit(frame, **_design(phase_one=["W1", "Y", "case"], certain="case")).single()
            )
        np.testing.assert_allclose(
            result["ate"].influence_curve[cases], bare["ate"].influence_curve[cases], atol=1e-12
        )
        assert not np.allclose(
            result["ate"].influence_curve[~cases], bare["ate"].influence_curve[~cases]
        )

    def test_the_sampling_model_trains_on_the_rows_not_certain(self) -> None:
        """Review 1, minor 3: the model of pi is fitted on the free rows only.

        A fit on every row (``fit_mask=None`` in ``_fit_sampling``) mixes the certain rows,
        all sampled, into the model of the others.
        """
        seen: list[tuple[int, float]] = []

        class Recording(LogisticRegression):
            def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
                seen.append((len(X), float(np.mean(y))))
                return super().fit(X, y, sample_weight=sample_weight)

        frame = law.case_cohort(2000, 9)
        _glm(sampling_learner=Recording(max_iter=1000)).fit(
            frame, **_design(phase_one=["W1", "Y", "case"], certain="case")
        )
        free = frame["case"].to_numpy() == 0.0
        assert seen
        for rows, share in seen:
            assert rows == int(free.sum())
            assert share == pytest.approx(float(frame["C"].to_numpy()[free].mean()), abs=1e-12)


class TestFolds:
    """T-A9: one fold partition of the cohort, stratified by C, read by every nuisance."""

    def test_one_partition(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The cost check's plan step repeats these draws; count the fit's own (X138).
        from cleverly.learners import _cost

        monkeypatch.setattr(_cost, "COSTS", {})
        seen: list[np.ndarray] = []
        original = two_phase._design_engine

        def recording(estimator: Any, folds: Any, seed: int) -> Any:
            seen.append(np.asarray(folds.assignment))
            return original(estimator, folds, seed)

        monkeypatch.setattr(two_phase, "_design_engine", recording)
        calls: list[np.ndarray] = []
        from cleverly.estimators import _nuisance

        cross = _nuisance.cross_fit_predictions

        def watched(*args: Any, **kwargs: Any) -> Any:
            calls.append(np.asarray(args[4].assignment))
            return cross(*args, **kwargs)

        monkeypatch.setattr(_nuisance, "cross_fit_predictions", watched)
        frame = law.cohort(1200, 8)
        result = _glm(cross_fit=True, n_folds=3).fit(frame, **_design()).single()
        assignment = np.asarray(result.nuisance.folds.assignment)
        assert len(seen) == 1 and np.array_equal(seen[0], assignment)
        assert calls and all(np.array_equal(fold, assignment) for fold in calls)
        selected = frame["C"].to_numpy() == 1.0
        shares = [selected[assignment == k].mean() for k in range(3)]
        assert max(shares) - min(shares) < 0.01


class TestBands:
    """T-A10: the band reads the augmented covariance."""

    def test_the_band_moves_with_the_augmentation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result = _glm_fit()
        assert result.simultaneous is not None
        monkeypatch.setattr(two_phase, "augmented", lambda e, b, fit, s, p: (dict(e), 0.0))
        unaugmented = _glm().fit(law.cohort(2000, 5), **_design()).single()
        assert unaugmented.simultaneous is not None
        width = np.diff(result.simultaneous.bands["ate"])[0]
        other = np.diff(unaugmented.simultaneous.bands["ate"])[0]
        assert abs(width - other) > 1e-3 * width
        # The reported band's width follows the reported standard error.
        assert result["ate"].std_error != pytest.approx(unaugmented["ate"].std_error, rel=1e-3)


def _without_design(data: Any) -> Any:
    """``data`` at the second pass's weights, with the two-phase record dropped."""
    plain = type(data).__new__(type(data))
    plain.__dict__.update(data.__dict__)
    object.__setattr__(plain, "two_phase", None)
    return plain


class TestRefits:
    """T-A11: refits, retargets and the derived ratio go through the design."""

    def test_refit_reproduces_the_fit(self) -> None:
        result = _glm_fit(cross_fit=True)
        again = result.estimator.refit(result.data, frozen_folds=(result.nuisance.folds,))
        for name in result.estimates:
            assert again[name].psi == pytest.approx(result[name].psi, abs=1e-10)
            np.testing.assert_allclose(
                again[name].influence_curve, result[name].influence_curve, atol=1e-10
            )

    def test_a_fixed_weight_refit_differs(self) -> None:
        result = _glm_fit()
        data = result.data
        fixed = result.estimator.refit(_without_design(data))
        off = ~np.asarray(data.two_phase.phase_two)
        assert np.allclose(fixed["ate"].influence_curve[off], 0.0)
        assert not np.allclose(result["ate"].influence_curve[off], 0.0)

    def test_truncation_curve_at_the_fit_bound(self) -> None:
        result = _glm_fit()
        own = result.config.g_bounds
        state = result.nuisance.design
        retargeted, _, _ = two_phase.retarget_design(
            result.estimator, result.data, result.nuisance, estimands=("ate",), g_bounds=own
        )
        assert retargeted["ate"].psi == pytest.approx(result["ate"].psi, abs=1e-10)
        np.testing.assert_allclose(
            retargeted["ate"].influence_curve, result["ate"].influence_curve, atol=1e-10
        )
        off = ~state.phase_two
        assert not np.allclose(retargeted["ate"].influence_curve[off], 0.0)
        table = result.diagnostics.truncation_curve().to_frame()
        fitted = table[table["is_fitted_bound"] & (table["estimand"] == "ate")]
        assert fitted["psi"].iloc[0] == pytest.approx(result["ate"].psi, abs=1e-10)
        assert fitted["std_err"].iloc[0] == pytest.approx(result["ate"].std_error, rel=1e-9)

    def test_refute_refits_go_through_the_design(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Review 1, minor 9: every refute replicate is a two-phase fit, augmented off phase 2.

        A spy on ``fit_two_phase`` counts the refits and keeps each one's curve; each must be
        nonzero on the C = 0 rows of its own data.  A fixed-weight refit, the control, is zero
        there, so the check can fail.
        """
        result = _glm_fit()
        refits: list[tuple[np.ndarray, np.ndarray]] = []
        original = two_phase.fit_two_phase

        def spy(estimator: Any, data: Any) -> Any:
            fitted = original(estimator, data)
            off = ~np.asarray(data.two_phase.phase_two)
            refits.append((np.asarray(fitted.estimates["ate"].influence_curve), off))
            return fitted

        monkeypatch.setattr(two_phase, "fit_two_phase", spy)
        tests = ["placebo", "subset", "random_common_cause"]
        report = result.diagnostics.refute(estimand="ate", tests=tests, n_replicates=2)
        assert len(report.to_frame()) == 3
        assert len(refits) >= len(tests) * 2
        for curve, off in refits:
            assert off.any() and not np.allclose(curve[off], 0.0)
        monkeypatch.undo()
        fixed = result.estimator.refit(_without_design(result.data))
        off = ~np.asarray(result.data.two_phase.phase_two)
        assert np.allclose(fixed["ate"].influence_curve[off], 0.0)

    def test_truncation_curve_at_a_second_bound(self) -> None:
        """Review 1, minor 9: a bound that truncates is a pass-2 refit with G and pi* held.

        The refit is the ordinary fit at the second pass's weights ``C u / pi*`` and the new
        bound, augmented with the fit's own basis, phase-one fit and ``pi*``.  Without the
        augmentation the curve is zero off phase two and the standard error moves.
        """
        result = _glm_fit()
        state = result.nuisance.design
        bound = 0.3
        table = result.diagnostics.truncation_curve([bound], estimands=["ate"]).to_frame()
        row = table[np.isclose(table["bound"], bound) & (table["estimand"] == "ate")]
        assert row["truncated_fraction"].iloc[0] > 0.0
        engine = copy.copy(result.estimator)
        engine.g_bounds = (bound, 1.0 - bound)
        refit = engine.refit(_without_design(result.data))
        rebuilt, _ = two_phase.augmented(
            refit.estimates, state.basis, state.phase_one_fit, state.phase_two, state.sampling
        )
        assert row["psi"].iloc[0] == pytest.approx(rebuilt["ate"].psi, abs=1e-10)
        assert row["std_err"].iloc[0] == pytest.approx(rebuilt["ate"].std_error, rel=1e-9)
        assert (
            abs(refit["ate"].std_error - rebuilt["ate"].std_error) > 1e-3 * refit["ate"].std_error
        )

    def test_placebo_with_the_treatment_in_v_is_refused(self) -> None:
        frame = law.cohort(800, 2).assign(A=lambda f: f["A"].fillna(0.0))
        result = _glm().fit(frame, **_design(phase_one=["W1", "Y", "A"])).single()
        with pytest.raises(CapabilityError) as caught:
            result.diagnostics.refute(estimand="ate", tests=["placebo"], n_replicates=2)
        _assert_refusal(caught.value, two_phase.PLACEBO_REFUSAL)

    def test_placebo_permutes_among_phase_two_rows(self) -> None:
        """The two-phase placebo permutes only the recorded codes and keeps every phase-one
        fill (the case-control placebo permutes the whole column)."""
        from cleverly.validation.refute import _permuted_treatment

        data = _glm_fit().data
        treatment = np.asarray(data.treatment, dtype=float)
        phase_two = np.asarray(data.two_phase.phase_two, dtype=bool)
        placebo = _permuted_treatment(data, np.random.default_rng(0))
        np.testing.assert_array_equal(placebo[~phase_two], treatment[~phase_two])
        assert sorted(placebo[phase_two]) == sorted(treatment[phase_two])
        assert not np.array_equal(placebo, treatment)

    @pytest.mark.parametrize(
        ("test", "refusal"),
        [
            ("dummy_outcome", two_phase.TWO_PHASE_GENERATED_REFUSAL),
            ("bootstrap_stability", two_phase.BOOTSTRAP_REFUSAL),
        ],
    )
    def test_unadapted_refutations_are_refused(self, test: str, refusal: Any) -> None:
        with pytest.raises(CapabilityError) as caught:
            _glm_fit().diagnostics.refute(estimand="ate", tests=[test], n_replicates=2)
        _assert_refusal(caught.value, refusal)

    def test_the_bounds_are_refused(self) -> None:
        with pytest.raises(CapabilityError) as caught:
            _glm_fit().sensitivity.omitted_confounding("ate")
        _assert_refusal(caught.value, two_phase.BOUND_REFUSAL)


class TestPreview:
    """T-A12: the planner raises the fit's refusals and counts every fit."""

    @pytest.mark.parametrize("case", sorted(set(REFUSALS) - {"declared_one"}))
    def test_preview_parity(self, case: str) -> None:
        build, arguments, refusal = REFUSALS[case]
        frame = _refusal_frame()
        with pytest.raises(CapabilityError) as caught:
            build()._planned_fits(frame, **_design(**arguments))
        assert caught.value.refusal == refusal

    def test_both_passes_and_the_design_learners_are_counted(self) -> None:
        frame = law.cohort(600, 2)
        plan = _glm()._planned_fits(frame, **_design())
        roles = {row.role for row in plan.rows}
        assert {"sampling_learner", "phase_one_learner"} <= roles
        ordinary = TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
        )._planned_fits(frame.fillna(0.0), outcome="Y", treatment="A", covariates=["W1", "W2"])
        outcome = sum(row.fits for row in plan.rows if row.role == "outcome_learner")
        single = sum(row.fits for row in ordinary.rows if row.role == "outcome_learner")
        assert outcome == 2 * single


class TestArms:
    """T-A13: the arms are in the basis, so the ATE keeps its MOVER interval."""

    def test_mover_and_arms(self) -> None:
        result = _glm_fit()
        ate = result["ate"]
        assert ate.interval_scale == "mover"
        assert ate.components is not None
        minuend, subtrahend = ate.components
        np.testing.assert_allclose(
            minuend.influence_curve - subtrahend.influence_curve, ate.influence_curve, atol=1e-9
        )

    def test_arms_left_out_of_the_basis_fail(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            two_phase, "_entries", lambda estimates: [(name, None) for name in estimates]
        )
        with warnings.catch_warnings(), pytest.raises((CapabilityError, ValueError)):
            warnings.simplefilter("ignore")
            _glm(estimands=("ate",)).fit(law.cohort(2000, 5), **_design())

    def test_evalue_reads_the_augmented_ratio(self) -> None:
        result = _glm_fit()
        value = result.sensitivity.evalue("rr")
        assert value.point == pytest.approx(
            float(result["rr"].psi + np.sqrt(result["rr"].psi * (result["rr"].psi - 1.0))),
            rel=1e-9,
        )

    def test_evalue_of_the_ate_retargets_through_the_design(self) -> None:
        """Review 1, minor 2: ``evalue("ate")`` retargets the arms to ``rr``.

        The full retarget at the fit's bound reproduces the fit, so its risk ratio is the
        reported ``rr``, which is ``ratio("ey1", "ey0")`` (T-A2).  A retarget that skips the
        augmentation, or targets the caller's estimands rather than the fit's, moves it.
        """
        result = _glm_fit()
        ratio = result.ratio("ey1", "ey0")
        assert result["rr"].psi == pytest.approx(ratio.psi, rel=1e-12)
        derived, reported = result.sensitivity.evalue("ate"), result.sensitivity.evalue("rr")
        assert derived.point == pytest.approx(reported.point, rel=1e-10)
        assert derived.limit == pytest.approx(reported.limit, rel=1e-10)


class TestReport:
    """Review 1, minor 11: the result states its design, and hides no fill as data."""

    def test_the_design_line_and_the_weights(self) -> None:
        result = _glm_fit()
        record = result.extra["two_phase"]
        facts = result.summary().facts
        assert facts["Design"] == (
            f"two-phase; cohort {record['n']:,}, phase two {record['n_phase_two']:,}; "
            "sampling probability fitted"
        )
        assert facts["Weights"].startswith("C / pi* (two-phase design); effective sample size")

    def test_the_certain_count_and_a_declared_probability(self) -> None:
        frame = law.case_cohort(2000, 9).assign(pi=lambda f: np.where(f["case"] == 1.0, 1.0, 0.3))
        result = (
            _glm()
            .fit(
                frame,
                **_design(phase_one=["W1", "Y", "case"], certain="case", sampling_probability="pi"),
            )
            .single()
        )
        record = result.extra["two_phase"]
        assert record["n_certain"] == int(frame["case"].sum())
        assert (
            result.summary()
            .facts["Design"]
            .endswith(f", {record['n_certain']:,} certain; sampling probability declared")
        )

    def test_the_group_load_and_the_capped_note_count_phase_two(self) -> None:
        """Review 2, minor 1: the denominators are the phase-two rows, not the cohort.

        Neither reads a fill value, so T-A7 cannot see them; only the count is wrong.
        """
        frame = law.mixed_cohort(1200, 8)
        result = _glm(g_bounds=(0.2, 0.8)).fit(frame, **_design()).single()
        n2 = result.extra["two_phase"]["n_phase_two"]
        assert n2 < len(frame)
        loads = result.diagnostics.support().group_score_load
        assert loads
        for load in loads.values():
            assert load["n_total"] == n2
            assert load["n_targeted"] <= n2
            assert load["total_ratio"] == pytest.approx(load["effective"] / n2, rel=1e-12)
        detail = result.validate()["support"].detail
        assert " Kish-equivalent mask rows" in detail
        assert f"/{len(frame)} Kish" not in detail
        capped = result.summary().note("weights_capped").text
        assert f" of {n2:,} rows" in capped
        assert f" of {len(frame):,} rows" not in capped

    def test_the_study_preview_reads_the_recorded_doses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Review 2, minor 1: the preview's dose fact reads phase two, not the fill.

        The far fill puts a dose outside the recorded range on every C = 0 row, so a fact
        over every row would print it as the range's end.
        """
        from cleverly import CausalStudy, PointTreatment

        monkeypatch.setattr(two_phase, "_fill_value", _far_fill)
        frame = law.dose_cohort(900, 4)
        design = PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2"),
            treatment_kind="continuous",
            phase_two="C",
            phase_one=("W1", "Y"),
        )
        facts = CausalStudy(frame, design=design).summary().facts
        dose = frame["A"].to_numpy()[frame["C"].to_numpy() == 1.0]
        assert facts["Dose (weighted)"] == (
            f"mean {dose.mean():.4g}, range [{dose.min():.3g}, {dose.max():.3g}]"
        )

    def test_the_study_preview_names_the_design(self) -> None:
        """The preview's Design and Weights facts name the two-phase design, before any fit."""
        from cleverly import CausalStudy, PointTreatment

        frame = law.case_cohort(900, 4)
        design = PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2"),
            phase_two="C",
            phase_one=("W1", "Y", "case"),
            certain="case",
        )
        facts = CausalStudy(frame, design=design).summary().facts
        n2, certain = int(frame["C"].sum()), int(frame["case"].sum())
        assert facts["Design"] == (
            f"one treatment decision; two-phase; cohort {len(frame):,}, phase two {n2:,}, "
            f"{certain:,} certain; sampling probability fitted"
        )
        assert facts["Weights"] == "two-phase design weights, C / pi with pi fitted by the fit"

    def test_the_weighted_population_note_names_the_design(self) -> None:
        """Review 2, nit 3: the note names the design weights and the cohort."""
        text = _glm_fit().summary().note("weighted_population").text
        assert text == vocabulary.WEIGHTED_POPULATION_DESIGN["two_phase"]

    def test_to_frame_writes_no_fill(self) -> None:
        frame = law.cohort(800, 2)
        result = _glm().fit(frame, **_design()).single()
        written = result.data.to_frame()
        off = _off_phase(frame)
        for name in ("W2", "A"):
            column = written[name].to_numpy(dtype=float)
            assert np.all(np.isnan(column[off]))
            np.testing.assert_array_equal(column[~off], frame[name].to_numpy()[~off])
        for name in ("W1", "Y"):
            assert not written[name].isna().any()


def test_case_control_and_two_phase_are_exclusive() -> None:
    with pytest.raises(DataError, match="two different sampling designs"):
        _refusing().fit(law.cohort(200, 1), **_design(case_control=CaseControl(prevalence=0.3)))


class TestStudyRoute:
    """``CausalStudy.estimate`` passes the design learners and bound through to the point TMLE."""

    #: The study-route fit and the engine fit run the same code on the same rows.
    RTOL = 1e-12

    @staticmethod
    def _study_fit(frame: pd.DataFrame, **learners: Any) -> Any:
        from cleverly import ATE, CausalStudy, PointTreatment

        design = PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2"),
            phase_two="C",
            phase_one=("W1", "Y"),
        )
        return CausalStudy(frame, design=design).estimate(
            ATE(),
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
            **learners,
        )

    def test_both_learners_match_the_engine_fit(self) -> None:
        frame = law.cohort(1000, 5)
        learners = {
            "sampling_learner": LogisticRegression(max_iter=1000),
            "phase_one_learner": LinearRegression(),
        }
        study = self._study_fit(frame, **copy.deepcopy(learners))
        # The basis of G_n is read off the reported curves, so the engine reports the same set.
        engine = (
            _glm(estimands=study.estimator.estimands, **copy.deepcopy(learners))
            .fit(frame, **_design())
            .single()
        )
        assert type(study.estimator.sampling_learner) is LogisticRegression
        assert type(study.estimator.phase_one_learner) is LinearRegression
        assert sorted(study.estimates) == sorted(engine.estimates)
        for name in study.estimates:
            ours, theirs = study.estimates[name], engine.estimates[name]
            np.testing.assert_allclose(ours.psi, theirs.psi, rtol=self.RTOL)
            np.testing.assert_allclose(ours.std_error, theirs.std_error, rtol=self.RTOL)
            np.testing.assert_allclose(
                ours.influence_curve, theirs.influence_curve, rtol=self.RTOL, atol=1e-14
            )

    @pytest.mark.parametrize("name", ["sampling_learner", "phase_one_learner"])
    def test_each_learner_reaches_the_fit(self, name: str) -> None:
        """A witness: another learner in the slot moves the estimate, so it is not dropped."""
        frame = law.cohort(1000, 5)
        learners: dict[str, Any] = {
            "sampling_learner": LogisticRegression(max_iter=1000),
            "phase_one_learner": LinearRegression(),
        }
        reference = self._study_fit(frame, **copy.deepcopy(learners)).estimates["ate"].psi
        learners[name] = (
            HistGradientBoostingClassifier(max_iter=20, random_state=0)
            if name == "sampling_learner"
            else HistGradientBoostingRegressor(max_iter=20, random_state=0)
        )
        moved = self._study_fit(frame, **learners).estimates["ate"].psi
        assert abs(moved - reference) > 1e-6

    def test_the_sampling_bound_reaches_the_fit(self) -> None:
        frame = law.cohort(1000, 5)
        learners = {
            "sampling_learner": LogisticRegression(max_iter=1000),
            "phase_one_learner": LinearRegression(),
        }
        fit = self._study_fit(frame, sampling_bounds=0.1, **learners)
        assert fit.estimator.sampling_bounds == 0.1
        assert fit.extra["two_phase"]["sampling_bounds"][0] == 0.1
        default = self._study_fit(frame, **learners).extra["two_phase"]["sampling_bounds"][0]
        assert default == pytest.approx(5.0 / (np.sqrt(1000) * np.log(1000)))

    @pytest.mark.parametrize(
        ("group", "name", "value"),
        [
            ("models", "sampling_learner", LogisticRegression()),
            ("models", "phase_one_learner", LinearRegression()),
            ("targeting", "sampling_bounds", 0.02),
        ],
    )
    def test_a_longitudinal_translation_refuses_each_setting(
        self, group: str, name: str, value: Any
    ) -> None:
        from cleverly import ModelSpec, Targeting, TMLEMethod
        from cleverly.exceptions import MethodConfigurationError

        kind = {"models": ModelSpec, "targeting": Targeting}[group]
        method = TMLEMethod(**{group: kind(**{name: value})})
        with pytest.raises(MethodConfigurationError, match=name):
            method.estimator_kwargs(longitudinal=True)
