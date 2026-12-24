"""Shared failures keep their route, draw and reason through worker and refit boundaries."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from cleverly import ReplicateDesign
from cleverly._inference_status import PARAMETER_STATUSES, precedent_status, status_record
from cleverly._refusal import RefusalReason
from cleverly.data.replicates import resolve_replicates
from cleverly.estimators._treatment_failure import (
    TargetingSafetyError,
    targeting_attempt,
    targeting_record,
)
from cleverly.exceptions import DataError
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.inference.influence import make_estimate
from cleverly.inference.replicate import refit_estimates


@pytest.mark.parametrize(
    ("component", "label"),
    [("composite", "composite mechanism"), ("joint_product", "joint product")],
)
def test_missing_dr_labels_preserve_the_component_code(component, label):
    failure = TreatmentFailure("invalid divisor", "entry", component=component, route="missing")
    record = targeting_record(failure, 1, 7)
    assert record.code == "drtmle_targeting_unsafe"
    assert record.component == component and record.detail["route"] == "missing"
    assert f"the {label} update" in record.message


@pytest.mark.parametrize(
    ("method", "component"),
    [("incremental", "mechanism"), ("coupled projection", "projection")],
)
def test_shared_targeting_method_and_stage_survive_nested_draw_and_worker(method, component):
    failure = TreatmentFailure(
        "inner cap",
        "final_read",
        method=method,
        component=component,
        equation="score",
        last_safe={"round": 1},
        proposal={"round": 2},
    )
    with (
        pytest.raises(TargetingSafetyError) as caught,
        targeting_attempt(3, 17),
        targeting_attempt(),
    ):
        raise failure
    error = pickle.loads(pickle.dumps(caught.value))
    assert error.refusal.reason == RefusalReason.INVALID_DECLARATION
    assert all(word in str(error) for word in (method, component, "final read"))
    record = error.record
    assert record.code == "targeting_unsafe" and record.method == method
    assert record.detail == failure.detail
    assert (record.reason, record.stage, record.equation) == ("inner cap", "final_read", "score")
    assert (record.draw, record.seed) == (3, 17)


def test_adaptive_key_and_draw_failure_have_the_same_reason():
    failure = TreatmentFailure("invalid carry", "training", key="arm", fold=2)
    record = targeting_record(failure, 0, 5, method="AdaptiveIPTW")
    with pytest.raises(TargetingSafetyError) as caught, targeting_attempt(1, 12):
        raise TargetingSafetyError.from_record(record)
    assert caught.value.record == record
    assert record.component == "mechanism" and record.code == "targeting_unsafe"
    assert str(caught.value) == (
        "AdaptiveIPTW withheld affected results because a mechanism update failed "
        "a targeting safety check."
    )
    with (
        pytest.raises(DataError, match="bad declaration"),
        targeting_attempt(method="AdaptiveIPTW"),
    ):
        raise DataError("bad declaration")


def test_shared_status_withholds_and_keeps_stronger_restrictions():
    code = "targeting_unsafe"
    status = status_record(code)
    assert code in PARAMETER_STATUSES
    assert status.code == RefusalReason.INVALID_DECLARATION
    assert status.interval == "withheld" and status.reopened_by is None
    assert precedent_status([code, "stack_failure_plugin"]) == "stack_failure_plugin"
    assert precedent_status(["replicate_refit_plugin", code]) == code


@pytest.mark.parametrize("also_dr", [False, True])
def test_replicate_failure_codes_follow_precedence_and_keep_each_cause(also_dr):
    n = 8
    design = ReplicateDesign(columns=tuple(map(str, range(n))), type="JK1", combined=False)
    rw = resolve_replicates((1 - np.eye(n)) * n / (n - 1), np.ones(n), design, None, None)
    estimate = make_estimate("ate", 0.2, np.arange(n) - 3.5, n=n, rule_widened=False)
    refits = [(i, {"ate": estimate}, "") for i in range(n)]
    failures = [(1, targeting_record(TreatmentFailure("inner cap", "solve", method="incremental")))]
    if also_dr:
        failures.append((4, targeting_record(TreatmentFailure("unsafe probability", "entry"))))
    for index, failure in failures:
        refits[index] = (index, None, failure)
    out = refit_estimates({"ate": estimate}, refits, rw, support_of=None)["ate"]
    assert out.psi == estimate.psi and not out.supplies_inference
    assert out.inference == ("drtmle_targeting_unsafe" if also_dr else "targeting_unsafe")
    assert out.replicate.targeting_failures == tuple(failures)
    assert np.isnan(out.replicate.refit_variance)
