"""A rejected required targeting update must survive every public draw boundary."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from cleverly import ReplicateDesign
from cleverly._inference_status import status_record
from cleverly._refusal import RefusalReason
from cleverly.data import CausalData
from cleverly.data.replicates import resolve_replicates
from cleverly.estimators import DRTMLE
from cleverly.estimators._treatment_failure import TargetingSafetyError, targeting_attempt
from cleverly.estimators.drtmle import ReducedFit
from cleverly.exceptions import CleverlyError
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.inference.influence import make_estimate
from cleverly.inference.replicate import refit_estimates
from tests.conftest import linear_drtmle


@pytest.mark.parametrize("equation", ["(8)", "(10)", "(8) and (10)", "(9)"])
def test_worker_preserves_refusal_and_diagnostics(equation):
    component = "treatment" if equation == "(9)" else "outcome"
    with pytest.raises(CleverlyError) as caught, targeting_attempt(2, 421):
        raise TreatmentFailure(
            "max_iter_reached",
            "solve",
            component=component,
            equation=equation,
            step="closing:2",
            proposal=(0.3,),
            last_safe={"step": "closing:1"},
            rejected=({"group": "lower", "values": np.arange(4)},),
        )
    error = pickle.loads(pickle.dumps(caught.value))
    assert isinstance(error, TargetingSafetyError)
    assert error.refusal.reason == RefusalReason.INVALID_DECLARATION
    assert str(error) == (
        f"DR-TMLE inference is withheld because the {component} update failed "
        "a targeting safety check."
    )
    record = error.record
    assert record.code == "drtmle_targeting_unsafe"
    assert (record.component, record.equation, record.stage) == (component, equation, "solve")
    assert (record.reason, record.draw, record.seed) == ("max_iter_reached", 2, 421)
    assert record.detail["proposal"] == (0.3,)
    assert record.detail["last_safe"] == {"step": "closing:1"}
    assert record.detail["rejected"] == ({"group": "lower", "values": {"shape": (4,)}},)


@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("entry", [False, True])
def test_second_required_draw_blocks_aggregation(monkeypatch, bootstrap, entry):
    estimator = DRTMLE(
        **linear_drtmle(estimands=("ate",), n_folds=3, repeats=2, n_jobs=1, q_bounds=(0.0, 1.0))
    )
    data = CausalData.from_arrays(
        np.tile([0.1, 0.6, 0.7, 0.4], 24),
        np.tile([0, 1], 48),
        np.arange(96)[:, None],
    )
    seeds = []
    targeted = []
    original = DRTMLE._nuisances

    def nuisances(self, *args, **kwargs):
        seeds.append(kwargs["seed"])
        if entry and len(seeds) == 2:
            raise TreatmentFailure("unsafe probability", "entry", population="training", fold=1)
        return original(self, *args, **kwargs)

    def retarget(*args, **kwargs):
        targeted.append(True)
        if len(targeted) == 2:
            raise TreatmentFailure("bad score", "score", equation="(10)", component="outcome")
        return {}, {}, None

    def forbidden(*args):
        pytest.fail("a failed repeat must stop before combining draws")

    monkeypatch.setattr(DRTMLE, "_nuisances", nuisances)
    monkeypatch.setattr(DRTMLE, "_retarget_detailed", retarget)
    monkeypatch.setattr(DRTMLE, "_combine_repeats", forbidden)
    with pytest.raises(TargetingSafetyError) as caught:
        if bootstrap:
            estimator._bootstrap_point_estimates(data, None, ("ate",))
        else:
            estimator._fit_prepared(data)
    record = caught.value.record
    assert len(seeds) == 2 and (record.draw, record.seed) == (1, seeds[1])
    if entry:
        assert (record.component, record.equation, record.stage) == ("treatment", "(9)", "entry")
        assert record.detail["population"] == "training" and record.detail["fold"] == 1
        assert len(targeted) == int(bootstrap)
    else:
        assert (record.component, record.equation, record.stage) == ("outcome", "(10)", "score")


def test_direct_retarget_does_not_invent_draw_metadata(monkeypatch):
    estimator = DRTMLE(**linear_drtmle(estimands=("ate",), n_folds=3, n_jobs=1))

    def fail(*args, **kwargs):
        raise TreatmentFailure("unsafe probability", "entry")

    monkeypatch.setattr(estimator, "_retarget_classification", lambda *args, **kwargs: None)
    monkeypatch.setattr(estimator, "_retarget_detailed", fail)
    with pytest.raises(TargetingSafetyError) as caught:
        estimator.retarget(None, None, estimands=("ate",))
    assert caught.value.record.draw is None and caught.value.record.seed is None


def test_later_replay_failure_disables_stale_first_companion():
    def repeat(failure):
        reduction = SimpleNamespace(evaluation="first", evaluation_failure=failure)
        return SimpleNamespace(fluctuations={"mean": SimpleNamespace(reduction=reduction)})

    result = SimpleNamespace(repeats=(repeat(None), repeat(None)))
    assert ReducedFit.evaluation(result) == "first"
    result.repeats = (repeat(None), repeat({"stage": "carry"}))
    assert ReducedFit.evaluation(result) is None


def test_failed_replicate_keeps_safe_point_and_complete_failure():
    n = 8
    design = ReplicateDesign(columns=tuple(map(str, range(n))), type="JK1", combined=False)
    rw = resolve_replicates((1 - np.eye(n)) * n / (n - 1), np.ones(n), design, None, None)
    curve = np.arange(n) - (n - 1) / 2
    estimate = make_estimate("ate", 0.2, curve, n=n, rule_widened=False)
    with pytest.raises(TargetingSafetyError) as caught, targeting_attempt(0, 18):
        raise TreatmentFailure("long failure " * 10, "path", group="lower")
    record = caught.value.record
    status = status_record(record.code)
    assert status.code == RefusalReason.INVALID_DECLARATION and status.interval == "withheld"
    assert status.reopened_by is None
    refits = [(i, {"ate": estimate}, "") for i in range(n)]
    refits[3] = (3, None, record)
    out = refit_estimates({"ate": estimate}, refits, rw, support_of=None)["ate"]
    assert out.psi == estimate.psi and out.inference == record.code
    assert not out.supplies_inference
    assert np.isnan(out.replicate.refit_variance)
    assert out.replicate.failed_replicates == (3,)
    assert out.replicate.failures[0][1].endswith(record.reason)
    assert out.replicate.targeting_failures == ((3, record),)
