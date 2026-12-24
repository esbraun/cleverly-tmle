"""Entry-relative safety checks need neither an optimizer nor an outcome."""

import math

import numpy as np
import pytest

from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.fluctuation._treatment_path import TreatmentPath

_ARMS = (-1.0, 3.0)
_REFERENCE = (0.01, 0.99)


@pytest.mark.parametrize(
    ("start", "steps", "failure"),
    [
        (0.01, (0.015, 0.0225, 0.029, 0.031), "treatment_ratio_high"),
        (0.12, (0.08, 0.06, 0.041, 0.039), "treatment_ratio_low"),
    ],
)
def test_cumulative_across_closing(start, steps, failure):
    working = np.array([start, 0.5])
    path = TreatmentPath(working, np.ones(2), _ARMS, _REFERENCE)
    for value in steps[:-1]:
        working[0] = value
        path.check(working)
    # Closing still uses the original denominator even after in-place updates.
    working[0] = steps[-1]
    with pytest.raises(TreatmentFailure, match=failure) as exc:
        path.check(working)
    detail = exc.value.detail
    assert detail["arm"] == 3.0 and detail["stratum"] is None
    assert detail["group"] == ("reference_lower" if start == 0.01 else "q05")
    assert len(detail["groups"]) == 16
    working[0] = start
    assert all(r["R"] == 1 for r in path.check(working) if r["evaluable"])


@pytest.mark.parametrize(("start", "end"), [(0.125, 0.375), (0.375, 0.125)])
def test_threefold_equality_is_allowed(start, end):
    path = TreatmentPath(np.array([start]), np.ones(1), _ARMS, _REFERENCE)
    records = path.check(np.array([end]))
    assert records[8]["R"] == end / start
    assert records[0]["R"] == (1 - end) / (1 - start)
    assert all(r["K"] is None for r in records)


def test_weighted_ties_stratum_zero_mass_and_diagnostic_k():
    p = np.array([0.02, 0.02, 0.4, 0.005])
    weights = np.array([1.0, 1.0, 18.0, 0.0])
    treatment = np.array([3.0, -1.0, 3.0, -1.0])
    path = TreatmentPath(
        p, weights, _ARMS, _REFERENCE, treatment=treatment, strata=np.array([2, 2, 2, 7])
    )
    weights[:] = treatment[:] = 0
    current = np.array([0.01, 0.03, 0.4, 0.8])
    records = path.check(current)
    by_group = {(r["stratum"], r["group"]): r for r in records if r["arm"] == 3.0}
    assert len(by_group) == 24
    for name in ("q05", "q10"):
        group = by_group[2, name]
        assert group["n"] == 2 and group["mass"] == 2
        assert group["arm_count"] == 1 and group["K"] == 50
        assert group["R"] == 1 and group["lower_contacts"] == 1
        assert group["max_abs_log_ratio"] == pytest.approx(math.log(2))
    assert by_group[2, "q25"]["n"] == 3
    assert by_group[None, "reference_lower"]["n"] == 1
    assert by_group[2, "reference_lower"]["n"] == 0
    for record in records:
        if not record["mass"]:
            assert not record["evaluable"]
            assert record["R"] is record["K"] is record["max_abs_log_ratio"] is None


def test_tiny_stratum_can_veto_an_independent_arm():
    entry = np.array([[0.2, 0.5, 0.3], [0.2, 0.5, 0.3]])
    path = TreatmentPath(
        entry, np.array([1.0, 1e-20]), (2.0, 4.0, 6.0), _REFERENCE, strata=np.array([0, 1])
    )
    entry[1, 0] = 0.7
    with pytest.raises(TreatmentFailure, match="treatment_ratio_high") as exc:
        path.check(entry)
    detail = exc.value.detail
    assert (detail["arm"], detail["stratum"], detail["group"]) == (2.0, 1, "all")
    assert len(detail["groups"]) == 72


def test_binary_lower_and_nonfinite_inverse_veto():
    path = TreatmentPath(np.array([0.9]), np.ones(1), _ARMS, _REFERENCE)
    with pytest.raises(TreatmentFailure, match="treatment_ratio_high") as exc:
        path.check(np.array([0.5]))
    assert exc.value.detail["arm"] == -1
    path = TreatmentPath(
        np.array([0.25]), np.array([1e308]), _ARMS, _REFERENCE, treatment=np.array([3.0])
    )
    with pytest.raises(TreatmentFailure, match="nonfinite_path_statistic") as exc:
        path.check(np.array([0.25]))
    assert exc.value.detail["arm"] == 3
