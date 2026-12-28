"""Entry-relative displacement checks for composite and randomized DR-TMLE."""

import numpy as np
import pytest

from cleverly.fluctuation._missing_path import MissingPath
from cleverly.fluctuation._treatment_fit import TreatmentFailure

_ARMS = (-2.0, 4.0)


def _randomized(g, m, *, weights=None, **kwargs):
    return MissingPath(
        g,
        np.ones(4) if weights is None else weights,
        _ARMS,
        (0.125, 0.75),
        treatment=np.array([-2.0, -2.0, 4.0, 4.0]),
        observation=m,
        observed=np.array([True, False, False, True]),
        nuisance_bound=0.125,
        **kwargs,
    )


@pytest.mark.parametrize(("start", "end", "direction"), [(0.125, 0.5, "high"), (0.5, 0.125, "low")])
def test_composite_columns_move_independently_across_rounds(start, end, direction):
    p = np.full((2, 2), start)
    path = MissingPath(
        p,
        np.array([1.0, 3.0]),
        _ARMS,
        (0.0625, 0.75),
        treatment=np.array([-2.0, np.nan]),
    )
    p[:, 0] = 0.25
    proposal = path.check(p, arm=-2.0)
    assert proposal[0]["R"] == 0.25 / start
    assert proposal[0]["K"] == 1.0
    committed = path.check(p)
    assert committed[8]["R"] == 1.0 and committed[8]["K"] == 0.0
    p[:, 0] = end
    detail = path.check(p)[0]
    assert detail["failure"] is None
    assert detail["displacement"] == f"treatment_ratio_{direction}"
    assert (detail["component"], detail["arm"], detail["population"]) == ("composite", -2.0, "all")
    assert detail["R"] == end / start
    p[:, 0] = 0.25
    assert path.check(p) == committed


def test_each_factor_doubles_but_product_flags_shared_tilt():
    g = np.tile([0.75, 0.25], (4, 1))
    m = np.full_like(g, 0.25)
    path = _randomized(g, m)
    m[:, 1] = 0.5
    records = path.check(g, m, arm=4.0)
    assert {r["R"] for r in records if r["evaluable"]} == {1.0, 2.0}
    g[:] = 0.5
    groups = path.check(g, m)
    detail = next(r for r in groups if r.get("displacement") == "treatment_ratio_high")
    assert (detail["component"], detail["arm"]) == ("joint_product", 4.0)
    ratios = {
        r["component"]: r["R"]
        for r in groups
        if r["group"] == "all" and r["arm"] == 4.0 and r["population"] == "all"
    }
    assert ratios == {"treatment": 2, "observation": 2, "joint_product": 4}


def test_reciprocal_changes_do_not_hide_a_factor_flag():
    g = np.tile([0.5, 0.5], (4, 1))
    m = np.full_like(g, 0.125)
    path = _randomized(g, m)
    m[:, 1] = 0.5
    g[:] = [0.875, 0.125]
    groups = path.check(g, m)
    flags = {(r["component"], r.get("displacement")) for r in groups}
    assert ("treatment", "treatment_ratio_low") in flags
    assert ("observation", "treatment_ratio_high") in flags


@pytest.mark.parametrize(("row", "population"), [(0, "all"), (2, "within_arm")])
def test_off_arm_and_missed_outcomes_can_each_flag_observation(row, population):
    g = np.full((4, 2), 0.5)
    m = np.full_like(g, 0.125)
    # For row 2, dilution keeps every tied whole-population group safe.
    path = _randomized(g, m, weights=np.array([13.0, 1.0, 4.0, 1.0]))
    m[row, 1] = 0.5
    groups = path.check(g, m, arm=4.0)
    detail = next(r for r in groups if r.get("displacement") == "treatment_ratio_high")
    assert (detail["component"], detail["population"]) == ("observation", population)


def test_joint_product_within_arm_has_its_own_entry_ranks():
    g = np.tile([0.75, 0.25], (4, 1))
    m = np.full_like(g, 0.5)
    m[2, 1] = 0.25
    m[:2, 1] = 0.25
    path = _randomized(g, m)
    m[2, 1] = 0.5
    path.check(g, m, arm=4.0)
    g[2] = 0.5
    groups = path.check(g, m)
    detail = next(r for r in groups if r.get("displacement") == "treatment_ratio_high")
    assert (detail["component"], detail["population"], detail["group"]) == (
        "joint_product",
        "within_arm",
        "q05",
    )


def test_asymmetric_floors_zero_mass_strata_and_observed_indicators():
    g = np.tile([0.25, 0.75], (4, 1))
    m = np.full_like(g, 0.125)
    path = _randomized(
        g,
        m,
        weights=np.array([1.0, 3.0, 0.0, 2.0]),
        strata=np.array([0, 0, 1, 0]),
        n_strata=3,
    )
    groups = path.check(g, m)
    assert len(groups) == 2 * 5 * 4 * 8
    assert all(not r["evaluable"] for r in groups if r["stratum"] in (1, 2))
    by_group = {
        (r["component"], r["population"]): r
        for r in groups
        if r["arm"] == -2.0 and r["stratum"] is None and r["group"] == "reference_lower"
    }
    assert by_group["treatment", "all"]["cutoff"] == 0.25
    assert by_group["observation", "all"]["K"] is None
    assert by_group["observation", "within_arm"]["K"] == 2
    assert by_group["joint_product", "all"]["cutoff"] == 0.03125
    assert by_group["joint_product", "all"]["K"] == 32 / 6
    assert by_group["joint_product", "within_arm"]["K"] == 8


@pytest.mark.parametrize(("start", "end"), [(0.125, 0.375), (0.375, 0.125)])
def test_observation_and_joint_accept_exact_limits(start, end):
    g = np.full((4, 2), 0.5)
    m = np.full_like(g, start)
    path = _randomized(g, m)
    m[:] = end
    records = path.check(g, m)
    assert all(
        r["R"] == end / start for r in records if r["evaluable"] and r["component"] != "treatment"
    )


def test_invalid_entry_product_records_finite_value_and_stratum():
    g = np.full((4, 2), 0.5)
    m = np.full_like(g, 0.5)
    g[2, 1], m[2, 1] = 1e-200, 1e-120
    with pytest.raises(TreatmentFailure, match="invalid effective probability") as exc:
        _randomized(g, m, strata=np.array([0, 0, 1, 0]))
    detail = exc.value.detail
    assert (detail["component"], detail["population"], detail["arm"]) == (
        "joint_product",
        "all",
        4.0,
    )
    assert detail["stratum"] == 1
    assert detail["failure_kind"] == "nonfinite_reciprocal"
    assert detail["invalid_count"] == 1
    assert detail["invalid_value"] == 1e-320


@pytest.mark.parametrize(
    ("value", "kind", "reported"),
    [
        (np.nan, "nonfinite_probability", None),
        (1.25, "out_of_range_probability", 1.25),
    ],
)
def test_invalid_observation_proposal_reports_first_frozen_stratum(value, kind, reported):
    g = np.full((4, 2), 0.5)
    m = np.full_like(g, 0.5)
    codes = np.array([0, 1, 0, 1])
    path = _randomized(g, m, strata=codes)
    codes[:] = 0
    m[1, 1], m[2, 1] = value, 0.0
    with pytest.raises(TreatmentFailure, match="invalid effective probability") as exc:
        path.check(g, m, arm=4.0)
    detail = exc.value.detail
    assert (detail["component"], detail["population"], detail["arm"]) == ("observation", "all", 4.0)
    assert detail["stratum"] == 1
    assert detail["failure_kind"] == kind
    assert detail["invalid_count"] == 2
    assert detail["invalid_value"] == reported
