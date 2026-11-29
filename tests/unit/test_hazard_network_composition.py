"""Where a joint hazard learner goes, and the seam it fills (roadmap X94 part (b)).

These tests need no PyTorch: :class:`~cleverly.learners.torch.HazardNetwork` constructs without
it, every refusal is raised before any learner runs, and the seam is exercised by a test double
that satisfies :class:`~cleverly.learners._fitting.JointHazardLearner`.

- Every composition the plan refuses raises its text before a learner fits (a learner that
  fails when fitted is in every other slot, and the joint learner counts its fits).
- The seam: a stub joint learner that returns the classifier path's out-of-fold hazards
  reproduces that fit's estimates and influence curves, under both targeting algorithms. The
  witness that the stub is read at all: a stub that shifts its hazards moves the estimates.
- Each fold's joint learner receives its training rows' weights.
- The classifier path is pinned against a hand composition of its per-node fits, and against
  values recorded on a fixed panel before the joint path existed.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from cleverly.datasets import make_point_survival
from cleverly.estimators import TMLE
from cleverly.estimators._nuisance import cross_fit_predictions
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.learners import SuperLearner
from cleverly.learners._fitting import JointHazardLearner
from cleverly.learners.crossfit import Folds, make_folds
from cleverly.learners.torch import HazardNetwork
from cleverly.longitudinal import LTMLE, LongitudinalData, SurvivalCTMLE, SurvivalDRTMLE
from cleverly.longitudinal.hazard import (
    event_indicators,
    fit_hazards,
    hazard_network_design_reasons,
    level_plans,
)

NODES = 4
REGIMENS = {"never": 0, "always": 1}
COLUMNS: dict[str, Any] = {
    "outcome": {
        "relapse": [f"R{t}" for t in range(1, NODES + 1)],
        "death": [f"D{t}" for t in range(1, NODES + 1)],
    },
    "treatment": "A",
    "baseline": ["ID", "W1", "W2"],
    "censoring": [f"C{t}" for t in range(1, NODES + 1)],
}

MISPLACED = (
    "`HazardNetwork` gives every node's cause-specific hazards from one fit, so it is a hazard "
    'learner only: pass it as `outcome_learner=` with `survival_model="hazard"`. For a '
    "classifier in another slot use `TorchMLPClassifier`."
)
POOLED = (
    '`hazard_pooling="pooled"` pools one classifier over the nodes. `HazardNetwork` already '
    'fits every node at once. Leave `hazard_pooling` at `"node"`.'
)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    data, _ = make_point_survival(
        n=400,
        seed=5,
        layout="wide",
        causes=2,
        n_times=NODES,
        hazard_scale={1: 0.2, 2: 0.4, 3: 0.7},
    )
    return data.assign(ID=np.arange(len(data), dtype=float))[["ID", *data.columns]]


class Refuse(LogisticRegression):  # type: ignore[misc]
    """A classifier that fails if any fit reaches it."""

    def fit(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")


class Counted(HazardNetwork):
    """A hazard network that counts its fits and fits nothing."""

    fits: ClassVar[int] = 0

    def fit_hazards(self, *args: Any, **kwargs: Any) -> Any:
        Counted.fits += 1
        raise AssertionError("the joint learner ran before the refusal")


class TableHazards(BaseEstimator):  # type: ignore[misc]
    """A joint hazard learner that returns a table's hazards for each design row's unit and arm.

    The design is ``[ID, W1, W2, A]``, so column 0 names the unit and the last column the arm.
    ``shift`` adds to every hazard, the witness that the fit reads the stub at all.
    """

    def __init__(self, table: Any = None, shift: float = 0.0) -> None:
        self.table = table
        self.shift = shift

    def fit_hazards(
        self, design: Any, at_risk: Any, events: Any, weights: Any, empty_cells: Any
    ) -> TableHazards:
        self.width_ = np.asarray(design).shape[1]
        return self

    def predict_hazards(self, design: Any) -> np.ndarray:
        matrix = np.asarray(design, dtype=float)
        assert matrix.shape[1] == self.width_
        units = matrix[:, 0].astype(int)
        arms = matrix[:, -1].astype(int)
        table = np.asarray(self.table, dtype=float)
        return table[units, :, arms, :] * (1.0 + self.shift)


def _ltmle(**settings: Any) -> LTMLE:
    base: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": "iterative",
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "n_folds": 2,
        "random_state": 0,
        "simultaneous": False,
    }
    base.update(settings)
    return LTMLE(REGIMENS, **base)


def _fit(frame: pd.DataFrame, **settings: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _ltmle(**settings).fit(frame, **COLUMNS)


def _refused(call: Any) -> CapabilityError:
    Counted.fits = 0
    with pytest.raises(CapabilityError) as caught:
        call()
    assert Counted.fits == 0
    return caught.value


# ------------------------------------------------------------------ refusals


class TestRefusals:
    def test_the_protocol_needs_no_torch(self) -> None:
        assert isinstance(HazardNetwork(), JointHazardLearner)
        assert isinstance(TableHazards(), JointHazardLearner)
        assert not isinstance(LogisticRegression(), JointHazardLearner)

    @pytest.mark.parametrize(
        "slot", ["pseudo_learner", "treatment_learner", "censoring_learner", "competing_learner"]
    )
    def test_another_longitudinal_slot(self, slot: str) -> None:
        error = _refused(lambda: LTMLE(REGIMENS, **{slot: Counted()}))
        assert error.refusal.reason is RefusalReason.API_REDIRECTION
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED

    def test_a_slot_set_after_construction_is_refused_at_the_preflight(
        self, frame: pd.DataFrame
    ) -> None:
        estimator = _ltmle(treatment_learner=Refuse(), censoring_learner=Refuse())
        estimator.censoring_learner = Counted()
        error = _refused(lambda: estimator.fit(frame, **COLUMNS))
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED

    @pytest.mark.parametrize("slot", ["outcome_learner", "treatment_learner"])
    def test_a_point_learner(self, slot: str) -> None:
        error = _refused(lambda: TMLE(**{slot: HazardNetwork()}))
        assert str(error) == MISPLACED

    def test_a_super_learner_candidate(self) -> None:
        error = _refused(
            lambda: SuperLearner(library=[("net", HazardNetwork())], task="classification")
        )
        assert str(error) == MISPLACED

    def test_the_iterated_mean_model(self, frame: pd.DataFrame) -> None:
        error = _refused(
            lambda: _fit(
                frame,
                survival_model="iterated_mean",
                outcome_learner=Counted(),
                treatment_learner=Refuse(),
                censoring_learner=Refuse(),
            )
        )
        assert error.refusal.reason is RefusalReason.API_REDIRECTION
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED

    def test_pooled_hazards(self, frame: pd.DataFrame) -> None:
        error = _refused(
            lambda: _fit(
                frame,
                hazard_pooling="pooled",
                outcome_learner=Counted(),
                treatment_learner=Refuse(),
                censoring_learner=Refuse(),
            )
        )
        assert str(error).replace("Counted", "HazardNetwork") == POOLED

    def test_a_covariate_after_baseline(self) -> None:
        panel, _ = make_point_survival(n=200, seed=3, n_times=3, layout="wide", time_varying=True)
        error = _refused(
            lambda: LTMLE(
                {"a1": 1, "a0": 0},
                survival_model="hazard",
                targeting="one_step",
                outcome_learner=Counted(),
                treatment_learner=Refuse(),
                censoring_learner=Refuse(),
                n_folds=2,
            ).fit(
                panel,
                outcome=["Y1", "Y2", "Y3"],
                treatment="A",
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"], ["L3"]],
                censoring=["C1", "C2", "C3"],
            )
        )
        text = str(error).replace("Counted", "HazardNetwork")
        assert text == (
            "`HazardNetwork` maps the baseline covariates and the baseline treatment to every "
            "node's hazards, so it needs one baseline treatment and no covariate measured after "
            "baseline. This design has covariates measured after baseline ('L2', 'L3'). Use a "
            "classifier hazard learner, such as `TorchMLPClassifier`, which fits each node's "
            "design."
        )

    def test_a_node_1_block_outside_a_markov_window(self, frame: pd.DataFrame) -> None:
        panel = frame.assign(L1=np.random.default_rng(0).normal(size=len(frame)))
        data = LongitudinalData.from_frame(panel, **COLUMNS, time_varying=[["L1"], [], [], []])
        # The witness: without the window every node reads the node-1 block alike.
        assert hazard_network_design_reasons(data) == ()
        windowed = data.with_markov_order(0)
        estimator = _ltmle(
            outcome_learner=Counted(), treatment_learner=Refuse(), censoring_learner=Refuse()
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            error = _refused(lambda: estimator.fit(windowed))
        assert error.refusal.reason is RefusalReason.API_REDIRECTION
        assert str(error).replace("Counted", "HazardNetwork") == (
            "`HazardNetwork` maps the baseline covariates and the baseline treatment to every "
            "node's hazards, so it needs one baseline treatment and no covariate measured after "
            "baseline. This design has a node-1 covariate block that the Markov order 0 window "
            "leaves out of the later nodes. Use a classifier hazard learner, such as "
            "`TorchMLPClassifier`, which fits each node's design."
        )

    def test_a_treatment_at_several_nodes(self) -> None:
        from cleverly.datasets import make_longitudinal_survival

        panel, _ = make_longitudinal_survival(n=200, seed=12)
        error = _refused(
            lambda: LTMLE(
                {"a1": 1, "a0": 0},
                survival_model="hazard",
                outcome_learner=Counted(),
                treatment_learner=Refuse(),
                censoring_learner=Refuse(),
                n_folds=1,
            ).fit(
                panel.drop(columns=["L2"]),
                outcome=["Y1", "Y2"],
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                censoring=["C1", "C2"],
            )
        )
        assert "This design has a treatment decision at each of 2 nodes." in str(error)

    @pytest.mark.parametrize("estimator", [SurvivalDRTMLE, SurvivalCTMLE])
    def test_the_survival_estimators_check_the_slot_too(self, estimator: Any) -> None:
        error = _refused(lambda: estimator({"a1": 1, "a0": 0}, treatment_learner=HazardNetwork()))
        assert str(error) == MISPLACED

    def test_the_continuous_time_treatment_learner(self) -> None:
        from cleverly.survival import ContinuousSurvivalTMLE

        error = _refused(lambda: ContinuousSurvivalTMLE([1.0], treatment_learner=HazardNetwork()))
        assert str(error) == MISPLACED

    @pytest.mark.parametrize("slot", ["hazard_library", "censoring_library"])
    def test_a_continuous_time_survival_library_member(self, slot: str) -> None:
        from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

        error = _refused(lambda: ContinuousSurvivalTMLE([1.0], **{slot: [CoxHazard(), Counted()]}))
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED
        # Witness: the same library without the network constructs.
        assert ContinuousSurvivalTMLE([1.0], **{slot: [CoxHazard()]}) is not None

    @pytest.mark.parametrize("slot", ["hazard_library", "visit_library", "censoring_library"])
    def test_a_continuous_time_longitudinal_library_member(self, slot: str) -> None:
        from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard

        regimes = {"always": 1, "never": 0}
        error = _refused(
            lambda: ContinuousLongitudinalTMLE(
                [1.0], regimes=regimes, **{slot: [CoxHazard(), Counted()]}
            )
        )
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED
        # Witness: the same library without the network constructs.
        witness = ContinuousLongitudinalTMLE([1.0], regimes=regimes, **{slot: [CoxHazard()]})
        assert witness is not None

    def test_any_other_caller_of_resolve_learner(self) -> None:
        # Sensitivity analyses and other helpers resolve their learners here; only the
        # longitudinal estimators' hazard learner passes ``hazard_slot=True``.
        from cleverly.learners.super_learner import resolve_learner

        error = _refused(lambda: resolve_learner(Counted(), task="classification"))
        assert str(error).replace("Counted", "HazardNetwork") == MISPLACED
        assert isinstance(
            resolve_learner(Counted(), task="classification", hazard_slot=True), Counted
        )

    def test_a_direct_fit_or_probability_call(self) -> None:
        network = HazardNetwork()
        with pytest.raises(TypeError) as fitted:
            network.fit(np.zeros((4, 2)), np.zeros(4))
        with pytest.raises(TypeError) as predicted:
            network.predict_proba(np.zeros((4, 2)))
        assert str(fitted.value) == str(predicted.value) == MISPLACED

    @pytest.mark.parametrize("option", ["fit_rows", "current_levels"])
    def test_the_backward_pass_options(self, frame: pd.DataFrame, option: str) -> None:
        result = _fit(frame, n_folds=1)
        data = result.data
        Counted.fits = 0
        keywords: dict[str, Any] = (
            {"fit_rows": np.ones(data.n, dtype=bool), "levels": result.replay_recipe.hazard.levels}
            if option == "fit_rows"
            else {"current_levels": True, "levels": ()}
        )
        with pytest.raises(CapabilityError) as caught:
            fit_hazards(data, learner=Counted(), folds=Folds.single(data.n), **keywords)
        assert Counted.fits == 0
        name = "`fit_rows=`" if option == "fit_rows" else "`current_levels=True`"
        assert str(caught.value) == (
            f"{name} refits the hazards on each fold's rows at each node's own design, which "
            "`Counted`'s one baseline fit does not provide. Use a classifier hazard learner."
        )


# ------------------------------------------------------------------ the seam


@pytest.mark.parametrize("targeting", ["iterative", "one_step"])
def test_a_stub_with_the_classifier_hazards_reproduces_the_fit(
    frame: pd.DataFrame, targeting: str
) -> None:
    shipped = _fit(frame, targeting=targeting)
    table = shipped.initial_hazards.hazards
    stub = _fit(frame, targeting=targeting, outcome_learner=TableHazards(table))
    np.testing.assert_array_equal(stub.folds.assignment, shipped.folds.assignment)
    assert stub.initial_hazards.no_event_nodes == shipped.initial_hazards.no_event_nodes
    np.testing.assert_array_equal(stub.initial_hazards.hazards, table)
    assert stub.initial_hazards.network_diagnostics == ()
    assert len(stub.initial_hazards.diagnostics) == NODES * 2
    assert set(stub.estimates) == set(shipped.estimates)
    curves, expected = stub.influence_curves, shipped.influence_curves
    for name in shipped.estimates:
        np.testing.assert_allclose(
            stub.estimates[name].psi, shipped.estimates[name].psi, rtol=1e-12, atol=0
        )
        np.testing.assert_allclose(curves[name], expected[name], rtol=1e-12, atol=1e-15)
    # The witness: hazards the stub moves are the initial hazards and move the estimates (by
    # little, as targeting removes most of a hazard error), so the stub is what is read.
    moved = _fit(frame, targeting=targeting, outcome_learner=TableHazards(table, shift=0.1))
    np.testing.assert_allclose(moved.initial_hazards.hazards, 1.1 * table, rtol=1e-15)
    name = "cif_regimen[always, relapse @ t=2]"
    assert abs(moved.estimates[name].psi - shipped.estimates[name].psi) > 1e-6


def test_the_stub_fits_once_per_outer_fold(frame: pd.DataFrame) -> None:
    shipped = _fit(frame)
    calls: list[int] = []

    class Spy(TableHazards):
        def fit_hazards(self, design: Any, *args: Any) -> Any:
            calls.append(np.asarray(design).shape[0])
            return super().fit_hazards(design, *args)

    _fit(frame, outcome_learner=Spy(shipped.initial_hazards.hazards))
    assert sorted(calls) == sorted(int(np.sum(shipped.folds.assignment != f)) for f in range(2))


def test_each_fold_s_learner_receives_its_training_rows_weights(frame: pd.DataFrame) -> None:
    panel = frame.assign(wt=np.random.default_rng(1).uniform(0.5, 2.0, size=len(frame)))
    data = LongitudinalData.from_frame(panel, **COLUMNS, weights="wt")
    weights = np.asarray(data.weights, dtype=float)
    assert np.ptp(weights) > 0.5
    folds = make_folds(data.n, 3, random_state=0)
    received: list[Any] = []

    class Spy(TableHazards):
        def fit_hazards(
            self, design: Any, at_risk: Any, events: Any, weights: Any, empty_cells: Any
        ) -> Any:
            received.append(None if weights is None else np.asarray(weights, dtype=float).copy())
            return super().fit_hazards(design, at_risk, events, weights, empty_cells)

    fit_hazards(
        data, level_plans(data), learner=Spy(np.full((data.n, NODES, 2, 2), 0.05)), folds=folds
    )
    expected = [weights[train] for train, _ in folds]
    assert len(received) == len(expected) == 3
    for got, want in zip(received, expected, strict=True):
        assert got is not None
        np.testing.assert_array_equal(got, want)


# ------------------------------------------------------------------ the classifier path


def test_the_classifier_path_is_its_per_node_composition(frame: pd.DataFrame) -> None:
    """``fit_hazards`` with a classifier is the composition of its per-node regressions.

    Each cause's pseudo-hazard is cross-fitted on the rows at risk with no earlier event, and
    :math:`\\lambda_j = \\rho_j (1 - \\sum_{i < j} \\lambda_i)`; no network record is kept.
    """
    result = _fit(frame)
    data = result.data
    levels = result.replay_recipe.hazard.levels
    again = fit_hazards(data, levels, learner=LogisticRegression(max_iter=1000), folds=result.folds)
    np.testing.assert_array_equal(again.hazards, result.initial_hazards.hazards)
    assert again.network_diagnostics == ()
    at_risk, events = event_indicators(data)
    expected = np.zeros_like(again.hazards)
    for time in range(1, NODES + 1):
        design = data.history_design(time, include_current=True)
        predict = {
            plan.label: data.history_design(time, treatment=plan.values, include_current=True)
            for plan in levels
        }
        earlier = np.zeros(data.n, dtype=bool)
        taken = np.zeros((data.n, len(levels)))
        for cause in range(2):
            rows = at_risk[:, time - 1] & ~earlier
            predictions, _ = cross_fit_predictions(
                LogisticRegression(max_iter=1000),
                design,
                events[:, time - 1, cause],
                data.weights,
                result.folds,
                task="classification",
                predict_designs=predict,
                fit_mask=rows,
                clip=(0.0, 1.0),
                constant_folds=[],
            )
            rho = np.column_stack([predictions[plan.label] for plan in levels])
            expected[:, time - 1, :, cause] = rho * (1.0 - taken)
            taken = taken + expected[:, time - 1, :, cause]
            earlier = earlier | (events[:, time - 1, cause] > 0)
    np.testing.assert_array_equal(again.hazards, expected)
    # The pin: values recorded at 142443ccc, before the joint path, with a solver tolerance at
    # which the optimum, not the solver's path, sets the digits (1e-13 gives the same bits).
    tight = fit_hazards(
        data, levels, learner=LogisticRegression(tol=1e-10, max_iter=10_000), folds=result.folds
    ).hazards
    np.testing.assert_allclose(tight.sum(), 199.10712164551833, rtol=1e-8)
    cells = [tight[7, 1, 1, 0], tight[123, 2, 0, 1], tight[399, 3, 1, 1], tight[50, 0, 1, 1]]
    np.testing.assert_allclose(
        cells,
        [0.025689857990416114, 0.04938884400817919, 0.004117962024927077, 0.02084491463961086],
        rtol=1e-8,
    )
