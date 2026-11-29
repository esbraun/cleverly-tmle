"""The PyTorch hazard network of roadmap X94 part (b): its loss, its folds and its fits.

``HazardNetwork`` gives every node's cause-specific hazards from one network of the baseline
design, one fit per outer fold. Each property that can hold by accident has a control:

- the loss is the weighted multinomial likelihood the targeting walks, checked against
  :func:`~cleverly.longitudinal.hazard.walk_loss` and a closed form; dropping the risk set from
  the loss breaks the match;
- integer weights equal duplicated rows, and a loss that drops the weights, or a fit without
  them, misses the duplicated fit;
- a fitted network unpickles and predicts with PyTorch blocked;
- on a lookup-table law the fitted hazards approach the table, and a network that cannot see
  the treatment misses its treatment-by-node interaction;
- a cell empty in one fold's training rows has zero hazard on that fold's held-out rows only,
  a cell empty in the whole sample is listed, and removing the fold mask makes the held-out
  hazard positive;
- a held-out unit's own events never reach its prediction, while they do reach the other
  fold's.
"""

from __future__ import annotations

import pickle
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly._planned_fits import refit_plan
from cleverly._support import IN_SAMPLE_NETWORK, IN_SAMPLE_NETWORK_REASON, support_for
from cleverly.datasets import make_point_survival
from cleverly.learners.crossfit import Folds, make_folds
from cleverly.learners.torch import HazardNetwork, NetworkDiagnostics
from cleverly.learners.torch.hazard import hazard_nll
from cleverly.longitudinal import (
    LTMLE,
    LongitudinalData,
    Separable,
    SurvivalCTMLE,
    SurvivalDRTMLE,
)
from cleverly.longitudinal import hazard as hazard_module
from cleverly.longitudinal.hazard import (
    HazardState,
    event_indicators,
    fit_hazards,
    hazard_inputs,
    level_plans,
    walk_loss,
)
from tests.unit._torch_support import import_torch

pytestmark = pytest.mark.torch
torch = import_torch()

NODES = 4
REGIMENS = {"never": 0, "always": 1}
COLUMNS: dict[str, Any] = {
    "outcome": {
        "relapse": [f"R{t}" for t in range(1, NODES + 1)],
        "death": [f"D{t}" for t in range(1, NODES + 1)],
    },
    "treatment": "A",
    "baseline": ["W1", "W2"],
    "censoring": [f"C{t}" for t in range(1, NODES + 1)],
}
SMALL: dict[str, Any] = {"hidden": (8,), "max_epochs": 15, "patience": 5, "random_state": 0}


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
    return data


def _ltmle(regimens: Any = None, **settings: Any) -> LTMLE:
    base: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": "iterative",
        "outcome_learner": HazardNetwork(**SMALL),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "n_folds": 2,
        "random_state": 0,
        "simultaneous": False,
    }
    base.update(settings)
    return LTMLE(REGIMENS if regimens is None else regimens, **base)


def _fit(frame: pd.DataFrame, **settings: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _ltmle(**settings).fit(frame, **COLUMNS)


def _data(frame: pd.DataFrame) -> LongitudinalData:
    return LongitudinalData.from_frame(frame, **COLUMNS)


def _swap(frame: pd.DataFrame, node: int, rows: np.ndarray) -> pd.DataFrame:
    """``frame`` with each death at ``node`` on ``rows`` turned into a relapse there."""
    out = frame.copy()
    hit = np.zeros(len(out), dtype=bool)
    hit[rows] = True
    hit &= out[f"D{node}"].to_numpy() == 1
    out.loc[hit, f"D{node}"] = 0.0
    out.loc[hit, f"R{node}"] = 1.0
    return out


# ------------------------------------------------------------------ the loss


class TestTheLoss:
    def _panel(self, frame: pd.DataFrame) -> tuple[LongitudinalData, np.ndarray, np.ndarray]:
        data = _data(frame.iloc[:60].reset_index(drop=True))
        rng = np.random.default_rng(1)
        n_levels = len(level_plans(data))
        # Arbitrary hazards per unit, node and level: (no event, relapse, death) sum to one.
        draws = rng.dirichlet([4.0, 1.0, 1.0], size=(data.n, NODES, n_levels))
        weights = rng.uniform(0.5, 2.0, size=data.n)
        return data, draws, weights

    def _three_ways(
        self, data: LongitudinalData, draws: np.ndarray, weights: np.ndarray
    ) -> tuple[float, float, float]:
        at_risk, events = event_indicators(data)
        observed = np.asarray(data.treatment[:, 0], dtype=np.int64)
        lam = draws[np.arange(data.n), :, observed]  # (n, T, 3) at the observed level
        # The closed form, one unit and node at a time.
        closed = 0.0
        for i in range(data.n):
            for k in range(NODES):
                if not at_risk[i, k]:
                    continue
                outcome = 0 if events[i, k].sum() == 0 else 1 + int(np.argmax(events[i, k]))
                closed -= weights[i] * np.log(lam[i, k, outcome])
        # The targeting's walk loss at the same hazards.
        plans = level_plans(data)
        inputs = hazard_inputs(data, plans, [np.ones((data.n, NODES)) for _ in plans], alpha=0.9999)
        inputs = replace(inputs, weights=weights)
        state = HazardState.from_hazards(draws[..., 1:], (-40.0, 40.0))
        walked = walk_loss(state, inputs)
        # The network's loss at logits whose softmax is the same hazards.
        losses = hazard_nll(
            torch,
            torch.as_tensor(np.log(lam), dtype=torch.float64),
            torch.as_tensor(at_risk, dtype=torch.float64),
            torch.as_tensor(events, dtype=torch.float64),
            torch.zeros((NODES, 2), dtype=torch.bool),
        )
        network = float((losses.numpy() * weights).sum())
        return closed, walked, network

    def test_the_network_loss_is_the_walk_loss_and_the_closed_form(
        self, frame: pd.DataFrame
    ) -> None:
        data, draws, weights = self._panel(frame)
        at_risk, events = event_indicators(data)
        # The panel holds every kind of cell: each cause, no event, and units off the risk set.
        assert events[..., 0].any() and events[..., 1].any() and (~at_risk).any()
        closed, walked, network = self._three_ways(data, draws, weights)
        assert closed > 0
        np.testing.assert_allclose(walked, closed, rtol=1e-12)
        np.testing.assert_allclose(network, closed, rtol=1e-12)

    def test_a_loss_without_the_risk_set_misses(self, frame: pd.DataFrame) -> None:
        # The mutation control: every cell counted, as if no unit left the risk set.
        data, draws, weights = self._panel(frame)
        at_risk, events = event_indicators(data)
        observed = np.asarray(data.treatment[:, 0], dtype=np.int64)
        lam = draws[np.arange(data.n), :, observed]
        mutated = hazard_nll(
            torch,
            torch.as_tensor(np.log(lam), dtype=torch.float64),
            torch.ones(at_risk.shape, dtype=torch.float64),
            torch.as_tensor(events, dtype=torch.float64),
            torch.zeros((NODES, 2), dtype=torch.bool),
        )
        closed, _, _ = self._three_ways(data, draws, weights)
        assert abs(float((mutated.numpy() * weights).sum()) - closed) > 1.0

    def test_a_masked_cell_has_zero_hazard_and_no_score(self) -> None:
        logits = torch.zeros((2, 1, 3), dtype=torch.float64)
        events = torch.tensor([[[0.0, 1.0]], [[0.0, 0.0]]], dtype=torch.float64)
        empty = torch.tensor([[False, True]])
        loss = hazard_nll(torch, logits, torch.ones((2, 1), dtype=torch.float64), events, empty)
        # The masked cause drops out: each unit's outcome is no event among two outcomes.
        np.testing.assert_allclose(loss.numpy(), [np.log(2.0), np.log(2.0)], rtol=1e-15)


# ------------------------------------------------------------------ the law


def _table_panel(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Three nodes, two causes, hazards from a lookup table of ``(node, a, w)``, no censoring."""
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    # table[k, a, w] = (relapse, death); relapse turns with the treatment at each node.
    table = np.zeros((3, 2, 2, 2))
    table[:, 1, :, 0] = np.array([0.05, 0.30, 0.05])[:, None]
    table[:, 0, :, 0] = np.array([0.30, 0.05, 0.30])[:, None]
    table[:, :, 0, 1] = 0.08
    table[:, :, 1, 1] = 0.20
    at_risk = np.zeros((n, 3), dtype=bool)
    events = np.zeros((n, 3, 2))
    alive = np.ones(n, dtype=bool)
    for k in range(3):
        at_risk[:, k] = alive
        lam = table[k, a, w]
        u = rng.random(n)
        relapse = alive & (u < lam[:, 0])
        death = alive & ~relapse & (u < lam[:, 0] + lam[:, 1])
        events[relapse, k, 0] = 1.0
        events[death, k, 1] = 1.0
        alive = alive & ~relapse & ~death
    design = np.column_stack([w, a]).astype(float)
    return design, at_risk, events, table


class TestTheLookupTableLaw:
    SETTINGS: ClassVar[dict[str, Any]] = {"hidden": (32, 32), "lr": 5e-3, "max_epochs": 200}

    def _errors(self, blind: bool) -> tuple[float, float]:
        """The largest and the mean absolute error over the 24 (node, cause, a, w) cells."""
        design, at_risk, events, table = _table_panel(12_000, 0)
        fitted = design.copy()
        if blind:
            fitted[:, 1] = 0.0  # the mutation: a network that cannot see the treatment
        net = HazardNetwork(**self.SETTINGS, random_state=0).fit_hazards(
            fitted, at_risk, events, None, None
        )
        grid = np.array([[w, a] for a in (0, 1) for w in (0, 1)], dtype=float)
        if blind:
            grid[:, 1] = 0.0
        predicted = net.predict_hazards(grid)  # (4, 3, 2)
        truth = np.stack([table[:, a, w] for a in (0, 1) for w in (0, 1)])
        error = np.abs(predicted - truth)
        return float(np.max(error)), float(np.mean(error))

    def test_the_fit_approaches_the_table(self) -> None:
        # Realised at the default SiLU activation: largest 0.046, mean 0.012 (ReLU: 0.041 and
        # 0.014). The smallest cells (node 3 at hazard 0.30) hold about 1,125 units, one
        # standard error 0.014, so 0.065 is under five of them. Both bounds stay under half the
        # blind control's errors (0.154 and 0.067).
        largest, mean = self._errors(blind=False)
        assert largest < 0.065
        assert mean < 0.025

    def test_a_network_without_the_treatment_misses_the_interaction(self) -> None:
        # The mutation control of the bounds above. Realised: largest 0.154, mean 0.067, so a
        # blind network fails the fit's bounds (0.065, 0.025) by more than twice, and these
        # floors sit between the two.
        largest, mean = self._errors(blind=True)
        assert largest > 0.1
        assert mean > 0.04


# ------------------------------------------------------------------ the folds


@contextmanager
def _no_fold_mask() -> Iterator[None]:
    """The mutation: no cell is held at zero in a fold's network."""
    original = hazard_module._fold_empty_cells
    hazard_module._fold_empty_cells = lambda events, weights, rows: np.zeros(
        events.shape[1:], dtype=bool
    )
    try:
        yield
    finally:
        hazard_module._fold_empty_cells = original


class TestFolds:
    def _setup(self, frame: pd.DataFrame) -> tuple[LongitudinalData, Any, np.ndarray]:
        folds = make_folds(len(frame), 2, random_state=0)
        assignment = folds.assignment
        # Deaths at node 3 only in fold 0 and none at node 4 anywhere.
        panel = _swap(frame, 3, np.flatnonzero(assignment == 1))
        panel = _swap(panel, 4, np.arange(len(panel)))
        data = _data(panel)
        return data, folds, assignment

    def test_empty_cells_per_fold_and_in_the_sample(self, frame: pd.DataFrame) -> None:
        data, folds, assignment = self._setup(frame)
        _at_risk, events = event_indicators(data)
        assert events[assignment == 0, 2, 1].sum() > 0
        assert events[assignment == 1, 2, 1].sum() == 0
        initial = fit_hazards(data, level_plans(data), learner=HazardNetwork(**SMALL), folds=folds)
        held = initial.hazards[:, 2, :, 1]
        # Fold 1 trains on fold 0's rows, which hold the deaths; fold 0 trains on none.
        np.testing.assert_array_equal(held[assignment == 0], 0.0)
        assert np.all(held[assignment == 1] > 0.0)
        np.testing.assert_array_equal(initial.hazards[:, 3, :, 1], 0.0)
        assert (4, 1) in initial.no_event_nodes and (3, 1) not in initial.no_event_nodes
        assert len(initial.network_diagnostics) == 2
        assert [record.fold for record in initial.network_diagnostics] == [1, 2]
        # The full sample: the in-sample fit lists the sample-empty cell only.
        single = fit_hazards(
            data, level_plans(data), learner=HazardNetwork(**SMALL), folds=Folds.single(data.n)
        )
        assert single.no_event_nodes == ((4, 1),)
        assert [record.fold for record in single.network_diagnostics] == [0]

    def test_without_the_fold_mask_the_held_out_hazard_is_positive(
        self, frame: pd.DataFrame
    ) -> None:
        data, folds, assignment = self._setup(frame)
        with _no_fold_mask():
            initial = fit_hazards(
                data, level_plans(data), learner=HazardNetwork(**SMALL), folds=folds
            )
        assert np.all(initial.hazards[assignment == 0, 2, :, 1] > 0.0)

    def test_a_held_out_unit_s_events_never_reach_its_prediction(self, frame: pd.DataFrame) -> None:
        folds = make_folds(len(frame), 2, random_state=0)
        data = _data(frame)
        _, events = event_indicators(data)
        unit = int(np.flatnonzero((folds.assignment == 0) & (events[:, 1, 1] > 0))[0])
        flipped = _data(_swap(frame, 2, np.array([unit])))
        assert not np.array_equal(event_indicators(flipped)[1], events)
        first = fit_hazards(data, level_plans(data), learner=HazardNetwork(**SMALL), folds=folds)
        second = fit_hazards(
            flipped, level_plans(flipped), learner=HazardNetwork(**SMALL), folds=folds
        )
        fold0 = folds.assignment == 0
        np.testing.assert_array_equal(second.hazards[fold0], first.hazards[fold0])
        # The witness: the other fold's network trained on the flipped unit, and moved.
        assert not np.array_equal(second.hazards[~fold0], first.hazards[~fold0])


# ------------------------------------------------------------------ the network itself


class TestTheLearner:
    def test_the_defaults_are_the_tuned_configuration(self) -> None:
        # The configuration chosen on the development laws and stated in the docstrings and in
        # docs/technical-reference/longitudinal-tmle.md; the torch-hazard-network study
        # measures it.
        params = HazardNetwork().get_params()
        assert {key: params[key] for key in params if key != "random_state"} == {
            "hidden": (64, 64, 64, 64),
            "activation": "silu",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "batch_size": 128,
            "max_epochs": 500,
            "patience": 20,
            "validation_fraction": 0.2,
        }

    def test_predictions_use_the_fitted_activation(self) -> None:
        design, at_risk, events, _ = _table_panel(300, 1)
        net = HazardNetwork(**SMALL, activation="silu").fit_hazards(
            design, at_risk, events, None, None
        )
        before = net.predict_hazards(design)
        # Changing the parameter after a fit must not change the fitted forward pass.
        net.set_params(activation="relu")
        assert net.activation_ == "silu"
        np.testing.assert_array_equal(net.predict_hazards(design), before)
        # The witness: a ReLU network from the same seed predicts other hazards.
        relu = HazardNetwork(**SMALL, activation="relu").fit_hazards(
            design, at_risk, events, None, None
        )
        assert relu.activation_ == "relu"
        assert not np.allclose(relu.predict_hazards(design), before)

    @pytest.mark.parametrize(("activation", "kind"), [("silu", "SiLU"), ("relu", "ReLU")])
    def test_the_numpy_forward_pass_is_the_trained_module(
        self, monkeypatch: pytest.MonkeyPatch, activation: str, kind: str
    ) -> None:
        from cleverly.learners.torch import hazard

        captured: list[object] = []
        original = hazard.train

        def keep(*args: object, **kwargs: object) -> object:
            captured.append(args[1])
            return original(*args, **kwargs)

        monkeypatch.setattr(hazard, "train", keep)
        design, at_risk, events, _ = _table_panel(300, 1)
        # One empty cell, so the mask is part of what is compared.
        empty = np.zeros((3, 2), dtype=bool)
        empty[2, 0] = True
        events[:, 2, 0] = 0.0
        net = HazardNetwork(**{**SMALL, "hidden": (8, 8)}, activation=activation).fit_hazards(
            design, at_risk, events, None, empty
        )
        module = captured[0]
        assert {type(block).__name__ for block in module} == {"Linear", kind}  # type: ignore[attr-defined]
        assert sum(type(block).__name__ == kind for block in module) == 2  # type: ignore[attr-defined]
        scaled = torch.as_tensor((design - net.x_centre_) / net.x_scale_, dtype=torch.float32)
        with torch.no_grad():
            logits = module(scaled).double().reshape(-1, 3, 3)  # type: ignore[operator]
        mask = torch.zeros((3, 3), dtype=torch.bool)
        mask[:, 1:] = torch.as_tensor(empty)
        expected = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)[..., 1:].numpy()
        predicted = net.predict_hazards(design)
        np.testing.assert_allclose(predicted, expected, rtol=1e-5, atol=1e-6)
        assert np.all(predicted[:, 2, 0] == 0.0)

    def test_an_unknown_activation_is_refused(self) -> None:
        design, at_risk, events, _ = _table_panel(100, 1)
        with pytest.raises(ValueError, match="activation must be one of"):
            HazardNetwork(**SMALL, activation="tanh").fit_hazards(
                design, at_risk, events, None, None
            )

    def test_one_seed_is_bitwise_and_a_fitted_network_pickles(self) -> None:
        design, at_risk, events, _ = _table_panel(500, 1)
        first = HazardNetwork(**SMALL).fit_hazards(design, at_risk, events, None, None)
        torch.manual_seed(7)
        second = HazardNetwork(**SMALL).fit_hazards(design, at_risk, events, None, None)
        np.testing.assert_array_equal(first.predict_hazards(design), second.predict_hazards(design))
        other = HazardNetwork(**{**SMALL, "random_state": 1}).fit_hazards(
            design, at_risk, events, None, None
        )
        assert not np.array_equal(first.predict_hazards(design), other.predict_hazards(design))
        restored = pickle.loads(pickle.dumps(first))
        np.testing.assert_array_equal(
            restored.predict_hazards(design), first.predict_hazards(design)
        )

    def test_a_fitted_network_unpickles_and_predicts_without_torch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        design, at_risk, events, _ = _table_panel(300, 1)
        fitted = HazardNetwork(**SMALL).fit_hazards(design, at_risk, events, None, None)
        expected = fitted.predict_hazards(design)
        payload = pickle.dumps(fitted)
        # PR A's block: a ``None`` entry makes every import of the name raise ImportError, so
        # a tensor left on the fitted object or a torch import in the prediction fails here.
        for name in [name for name in sys.modules if name == "torch" or name.startswith("torch.")]:
            monkeypatch.setitem(sys.modules, name, None)
        with pytest.raises(ImportError):
            import torch as _blocked  # noqa: F401
        restored = pickle.loads(payload)
        np.testing.assert_array_equal(restored.predict_hazards(design), expected)

    def test_hazards_and_the_no_event_probability_sum_to_one(self) -> None:
        design, at_risk, events, _ = _table_panel(500, 1)
        empty = np.zeros((3, 2), dtype=bool)
        empty[1, 0] = True
        net = HazardNetwork(**SMALL).fit_hazards(design, at_risk, events, None, empty)
        hazards = net.predict_hazards(design)
        assert np.all(hazards >= 0.0) and np.all(hazards.sum(axis=-1) < 1.0)
        np.testing.assert_array_equal(hazards[:, 1, 0], 0.0)
        assert np.all(hazards[:, 0, 0] > 0.0)


# ------------------------------------------------------------------ weights


def _weighted_panel() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The lookup-table panel with a continuous column and integer weights 1, 2 and 3."""
    design, at_risk, events, _ = _table_panel(300, 1)
    noise = np.random.default_rng(3).uniform(-1.0, 1.0, size=300)
    return np.column_stack([design, noise]), at_risk, events, np.tile([1.0, 2.0, 3.0], 100)


class TestWeights:
    # Full batches, nothing held for validation and a fixed number of epochs: each epoch is one
    # gradient step on the weighted mean loss, which an integer weight and a duplicated row give
    # alike, and the weighted standardisation is the duplicated sample's.
    SETTINGS: ClassVar[dict[str, Any]] = {
        "hidden": (8,),
        "lr": 1e-2,
        "max_epochs": 40,
        "patience": 40,
        "batch_size": 10_000,
        "validation_fraction": 0.0,
        "random_state": 0,
    }

    def _duplicated(self) -> np.ndarray:
        design, at_risk, events, weights = _weighted_panel()
        repeat = weights.astype(int)
        net = HazardNetwork(**self.SETTINGS).fit_hazards(
            np.repeat(design, repeat, 0),
            np.repeat(at_risk, repeat, 0),
            np.repeat(events, repeat, 0),
            None,
            None,
        )
        return net.predict_hazards(design)

    def _weighted(self, weights: np.ndarray | None) -> np.ndarray:
        design, at_risk, events, _ = _weighted_panel()
        net = HazardNetwork(**self.SETTINGS).fit_hazards(design, at_risk, events, weights, None)
        return net.predict_hazards(design)

    def test_integer_weights_equal_duplicated_rows(self) -> None:
        # Realised: 1e-8 apart, against 0.06 for each control below.
        weights = _weighted_panel()[3]
        np.testing.assert_allclose(self._weighted(weights), self._duplicated(), atol=1e-5)

    def test_a_fit_without_the_weights_misses_the_duplicated_fit(self) -> None:
        # The witness that the weights matter on this panel: one weight each.
        assert np.max(np.abs(self._weighted(None) - self._duplicated())) > 1e-2

    def test_a_loss_without_the_weights_misses_the_duplicated_fit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The mutation: the standardisation still reads the weights, the loss does not.
        from cleverly.learners.torch import hazard as network_module

        original = network_module.train

        def unweighted(
            torch: Any, module: Any, loss: Any, tensors: Any, weights: Any, **kw: Any
        ) -> Any:
            return original(torch, module, loss, tensors, torch.ones_like(weights), **kw)

        monkeypatch.setattr(network_module, "train", unweighted)
        weights = _weighted_panel()[3]
        assert np.max(np.abs(self._weighted(weights) - self._duplicated())) > 1e-2


# ------------------------------------------------------------------ the estimators


class TestIntegration:
    @pytest.mark.parametrize("targeting", ["iterative", "one_step"])
    def test_ltmle_fits_two_causes(self, frame: pd.DataFrame, targeting: str) -> None:
        result = _fit(frame, targeting=targeting)
        estimates = [result.estimates[name].psi for name in result.estimates]
        assert np.all(np.isfinite(estimates))
        assert any("death" in name for name in result.estimates)
        records = result.initial_hazards.network_diagnostics
        assert len(records) == 2 and all(isinstance(r, NetworkDiagnostics) for r in records)
        assert result.initial_hazards.diagnostics == tuple(() for _ in range(NODES * 2))

    def test_node_bounds(self, frame: pd.DataFrame) -> None:
        bounds = {"relapse": {1: (0.0, 0.3)}, "death": {1: (0.0, 0.3)}}
        result = _fit(frame, node_bounds=bounds)
        assert np.all(np.isfinite([result.estimates[name].psi for name in result.estimates]))

    def test_two_cause_orders_give_the_same_initial_hazards(self, frame: pd.DataFrame) -> None:
        # Equal by construction: the network never reads ``cause_order``, which only orders the
        # classifier path's sequential regressions. What this checks is that a separable fit
        # runs with the network under either order.
        fits = [
            _fit(
                frame,
                targeting="one_step",
                regimens={
                    "a0": 0,
                    "a1": 1,
                    "sep": Separable(arms={"death": 0, "relapse": 1}, first=first),
                },
            )
            for first in ("death", "relapse")
        ]
        np.testing.assert_array_equal(
            fits[0].initial_hazards.hazards, fits[1].initial_hazards.hazards
        )
        assert any("sep" in name for name in fits[0].estimates)

    def test_a_shift_at_a_continuous_baseline_node(self) -> None:
        from cleverly.interventions import Shift

        rng = np.random.default_rng(4)
        n = 400
        w = rng.uniform(-1, 1, size=n)
        dose = rng.uniform(0.0, 2.0, size=n) + 0.2 * w
        panel: dict[str, Any] = {"W1": w, "A": dose}
        alive = np.ones(n, dtype=bool)
        for k in (1, 2):
            kept = rng.random(n) > 0.05
            event = rng.random(n) < 1.0 / (1.0 + np.exp(2.0 - 0.8 * dose + 0.5 * w))
            panel[f"C{k}"] = np.where(alive, kept.astype(float), np.nan)
            panel[f"Y{k}"] = np.where(alive & kept, event.astype(float), np.nan)
            alive = alive & kept & ~event
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = LTMLE(
                {"up": Shift(0.5, cap=2.2)},
                survival_model="hazard",
                targeting="one_step",
                outcome_learner=HazardNetwork(**SMALL),
                treatment_learner=LogisticRegression(max_iter=1000),
                censoring_learner=LogisticRegression(max_iter=1000),
                n_folds=2,
                random_state=0,
                simultaneous=False,
            ).fit(
                pd.DataFrame(panel),
                outcome=["Y1", "Y2"],
                treatment="A",
                baseline=["W1"],
                censoring=["C1", "C2"],
                continuous_treatment=["A"],
            )
        initial = result.initial_hazards
        slots = initial.slots["up"]
        assert slots.shape[2] == 2
        # Slot 0 is the observed dose; the shifted slot reads its own design and moves.
        np.testing.assert_array_equal(initial.observed, slots[:, :, 0, :])
        assert not np.allclose(slots[:, :, 1, :], slots[:, :, 0, :])
        assert np.isfinite(result.estimates["risk_regimen[up @ t=1]"].psi)

    def test_survival_drtmle_and_ctmle_read_the_same_initial_hazards(self) -> None:
        rng = np.random.default_rng(2)
        n = 300
        w1, w2 = rng.normal(size=n), rng.normal(size=n)
        a = rng.binomial(1, 0.5, size=n)
        event_time = rng.integers(1, 5, size=n).astype(float)
        censor = rng.random(n) < 0.15
        survival = pd.DataFrame(
            {
                "time": np.minimum(event_time, 3.0),
                "event": ((event_time <= 3.0) & ~censor).astype(int),
                "A": a,
                "W1": w1,
                "W2": w2,
            }
        )
        data = LongitudinalData.from_time_to_event(
            survival,
            time="time",
            event="event",
            treatment="A",
            baseline=["W1", "W2"],
            grid=[1.0, 2.0, 3.0],
        )
        arms = {"a1": 1, "a0": 0}
        common: dict[str, Any] = {
            "reference": "a0",
            "outcome_learner": HazardNetwork(**SMALL),
            "treatment_learner": LogisticRegression(max_iter=1000),
            "censoring_learner": LogisticRegression(max_iter=1000),
            "random_state": 0,
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plain = LTMLE(arms, survival_model="hazard", n_folds=2, **common).fit(data)
            drift = SurvivalDRTMLE(arms, n_folds=2, horizons=[3.0], **common).fit(data)
            single = LTMLE(arms, survival_model="hazard", n_folds=1, **common).fit(data)
            collaborative = SurvivalCTMLE(
                arms,
                reference="a0",
                outcome_learner=HazardNetwork(**SMALL),
                random_state=0,
            ).fit(data)
        np.testing.assert_array_equal(drift.folds.assignment, plain.folds.assignment)
        np.testing.assert_array_equal(drift.initial_hazards.hazards, plain.initial_hazards.hazards)
        np.testing.assert_array_equal(
            collaborative.initial_hazards.hazards, single.initial_hazards.hazards
        )
        assert len(collaborative.initial_hazards.network_diagnostics) == 1


# ------------------------------------------------------------------ reports, plots, plans


class TestReadings:
    @pytest.fixture(scope="class")
    def result(self, frame: pd.DataFrame) -> Any:
        return _fit(frame)

    def test_the_nuisance_report_shows_each_fold_s_training(self, result: Any) -> None:
        report = result.diagnostics.nuisance_models()
        assert report.networks == result.initial_hazards.network_diagnostics
        assert len(report.networks) == 2
        text = str(report.summary())
        assert "Hazard network training, by outer fold" in text
        assert any(row.role == "hazard" for row in report.rows)

    def test_the_learners_plot_draws_each_fold_s_losses(self, result: Any) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from cleverly.plotting import learners

        fig = learners(result)
        try:
            assert fig.texts[0].get_text() == "Hazard network training"
            lines = [
                line
                for axis in fig.axes
                for line in axis.get_lines()
                if line.get_gid() == "cleverly-network-validation-loss"
            ]
            assert len(lines) == 2
            record = result.initial_hazards.network_diagnostics[0]
            np.testing.assert_array_equal(lines[0].get_ydata(), record.validation_loss)
        finally:
            plt.close(fig)

    def test_beside_a_super_learner_the_plot_draws_its_panels(self, frame: pd.DataFrame) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from cleverly.learners import SuperLearner
        from cleverly.plotting import learners

        library = [
            ("logit", LogisticRegression(max_iter=1000)),
            ("ridge", LogisticRegression(C=0.1, max_iter=1000)),
        ]
        mixed = _fit(
            frame,
            treatment_learner=SuperLearner(library=library, task="classification", n_folds=2),
        )
        report = mixed.diagnostics.nuisance_models()
        # The fold records stay in the report, while the plot draws the Super Learner panels.
        assert report.networks == mixed.initial_hazards.network_diagnostics
        assert len(report.networks) == 2
        fig = learners(mixed)
        try:
            assert all(text.get_text() != "Hazard network training" for text in fig.texts)
            gids = {line.get_gid() for axis in fig.axes for line in axis.get_lines()}
            assert "cleverly-network-validation-loss" not in gids
        finally:
            plt.close(fig)

    def test_refit_plan_counts_one_network_fit_per_fold(self, result: Any) -> None:
        plan = refit_plan(result)
        rows = [row for row in plan.rows if row.learner == "HazardNetwork"]
        assert sum(row.fits for row in rows) == 2
        calls: list[int] = []
        original = HazardNetwork.fit_hazards

        def counted(self: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return original(self, *args, **kwargs)

        HazardNetwork.fit_hazards = counted  # type: ignore[method-assign]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result.estimator.refit(result.data)
        finally:
            HazardNetwork.fit_hazards = original  # type: ignore[method-assign]
        assert len(calls) == 2


class TestSupport:
    def _label(self, frame: pd.DataFrame, learner: Any, n_folds: int = 1, **settings: Any) -> Any:
        from cleverly._support import classify_key
        from tests.studies import support_cases

        estimator = _ltmle(n_folds=n_folds, outcome_learner=learner, **settings)
        observed = support_cases.capture(lambda: estimator.fit(frame, **COLUMNS))
        return classify_key(observed.key, observed.learners)

    def test_an_in_sample_network_fit_reads_experimental(self, frame: pd.DataFrame) -> None:
        plain = self._label(frame, LogisticRegression(max_iter=1000))
        network = self._label(frame, HazardNetwork(**SMALL))
        assert IN_SAMPLE_NETWORK not in plain.key.qualifiers
        assert IN_SAMPLE_NETWORK in network.key.qualifiers
        assert network.row is None
        support = support_for(network, "influence_curve")
        assert support.label == "experimental"
        assert IN_SAMPLE_NETWORK_REASON in support.reason
        # The witness: the plain in-sample fit keeps its row, and the network fit's nearest row
        # is that row, missed on the qualifier alone.
        assert plain.row is not None
        assert network.nearest is not None and network.nearest[0] == plain.row.id
        assert network.nearest[1] == ("qualifiers",)

    def test_a_cross_fitted_network_fit_keeps_the_plain_fit_s_row(
        self, frame: pd.DataFrame
    ) -> None:
        # The one-step walk at four nodes and two folds, which G32.competing covers.
        plain = self._label(
            frame, LogisticRegression(max_iter=1000), n_folds=2, targeting="one_step"
        )
        network = self._label(frame, HazardNetwork(**SMALL), n_folds=2, targeting="one_step")
        assert IN_SAMPLE_NETWORK not in network.key.qualifiers
        assert plain.row is not None and network.row is not None
        assert network.row.id == plain.row.id
