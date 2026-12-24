"""Unsafe refits retain their targeting audit and never select an aggregate."""

import pickle
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest

from cleverly.assessment import _simulated_item
from cleverly.estimators import DRTMLE
from cleverly.estimators._treatment_failure import TargetingSafetyError, targeting_attempt
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.validation.refute import _named_refit, _run_empirical_refits
from tests.conftest import linear_drtmle


def _unsafe(*args, **kwargs):
    with targeting_attempt(2, 71):
        raise TreatmentFailure("unsafe proposal", "closing", equation="(8)", last_safe={"step": 1})


def test_unsafe_cell_keeps_the_parent_but_withholds_the_grid_maximum(monkeypatch):
    frame = pd.DataFrame(
        {
            "W": np.tile(np.repeat([0, 1], 4), 8),
            "A": np.tile([0, 0, 1, 1], 16),
            "Y": np.tile([0, 1], 32),
        }
    )
    settings = linear_drtmle(estimands=("ate",), cross_fit=False, guard=("Q",), n_jobs=1)
    parent = DRTMLE(**settings).fit(frame, outcome="Y", treatment="A").single()
    original = parent["ate"].psi
    monkeypatch.setattr(parent.estimator, "refit", _unsafe)
    surface = simulated_confounding(
        parent,
        grid=ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0,)),
        random_state=31,
    )
    anchor, failed = surface.cells
    assert anchor.estimate == parent["ate"].psi == original
    assert failed.estimate is failed.displacement is None
    assert (failed.failure.replicate, failed.failure.seed) == (1, 31)
    assert failed.failure.error_type == "TargetingSafetyError"
    record = failed.targeting_failure
    assert (record.draw, record.seed, record.equation, record.stage) == (2, 71, "(8)", "closing")
    assert record.detail["last_safe"] == {"step": 1}
    detail = _simulated_item(surface, parent).detail
    assert "maximum displacement withheld" in detail
    assert "maximum successful displacement" not in detail


@pytest.mark.parametrize("preparation", [False, True])
def test_unsafe_draw_cannot_be_checkpointed_and_skipped(preparation):
    session = Mock()
    session.load.return_value = None
    refit = MagicMock()
    refit.data.family = "binomial"
    refit.__getitem__.return_value = SimpleNamespace(psi=0.3, plugin_std_error=0.1)

    def replace_data(index, seed):
        if preparation and index == 1:
            _unsafe()
        return index

    def fit(index, **options):
        if index == 1:
            _unsafe()
        return refit

    with pytest.raises(TargetingSafetyError) as caught:
        _run_empirical_refits(
            object(),
            estimand="ate",
            draws=((0, 30), (1, 31), (2, 32)),
            replacement=replace_data,
            expected_family="binomial",
            retain_preparation_failures=True,
            refit_estimator=lambda index: SimpleNamespace(refit=fit),
            session=session,
            test="bootstrap_stability",
        )
    session.save.assert_called_once()
    assert session.save.call_args.args[:2] == ("bootstrap_stability", 0)
    record = pickle.loads(pickle.dumps(caught.value)).record
    assert (record.draw, record.seed, record.reason) == (2, 71, "unsafe proposal")
    assert record.detail["replicate"] == 1
    assert record.detail["child_seed"] == 31
    assert record.detail["refutation_test"] == "bootstrap_stability"


def test_named_refit_keeps_the_targeting_record():
    with pytest.raises(TargetingSafetyError, match="on draw 7") as caught:
        _named_refit(_unsafe, "on draw 7", named=True)
    assert caught.value.record.detail["last_safe"] == {"step": 1}
