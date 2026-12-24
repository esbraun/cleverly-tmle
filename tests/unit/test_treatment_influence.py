"""Exact correction arithmetic with separate working and fitted treatment rules."""

from dataclasses import replace

import numpy as np
from numpy.testing import assert_array_equal

from cleverly.estimators._treatment_policy import EntryAudit, TreatmentPolicy
from cleverly.estimators.reduced import ReducedSet
from cleverly.estimators.targeting import ReductionFluctuation
from cleverly.fluctuation._treatment_step import TreatmentBlock
from cleverly.fluctuation.iterative import InitialFit
from cleverly.fluctuation.reduced import reduced_mechanism_covariate, reduced_outcome_submodel
from cleverly.inference.influence import reduced_correction_parts
from cleverly.validation.drtmle import (
    CorrectionCheck,
    CorrectionRow,
    _complete_margins,
    _production_contacts,
)

_FITTED = (0.25, 0.75)
_HELD = (0.125, 0.9375)
_FREE = TreatmentPolicy("complete", ("Q", "g"), "auto", "free", None, _FITTED, _FITTED, 100)
_A = np.array([0.0, 1.0])
_G = np.array([0.125, 0.9375])
_Q = InitialFit(np.full(2, 0.5), {a: np.full(2, 0.5) for a in _A})
_Y = np.array([1.0, 0.0])


def _binary() -> ReducedSet:
    return ReducedSet(
        qr=np.array([[0.875, 0.25], [0.125, -0.9375]]),
        gr1=np.array([[0.125, 0.875], [0.625, 0.875]]),
        gr2=np.array([[-0.5, 0.75], [1.25, -1.5]]),
        arms=(0.0, 1.0),
        g_bounds=_FITTED,
        treatment_policy=_FREE,
    )


def test_binary_working_residuals_and_held_gr1() -> None:
    reduced = _binary()
    # The lower complement 1/16 is below even the active lower bound.
    h = reduced_mechanism_covariate(reduced, _G, bounds=_FITTED)
    assert_array_equal(h, [[-1, 2], [-2, -1]])
    b = reduced_outcome_submodel(_A, reduced, bounds=_HELD)
    assert_array_equal(b.observed, [[-2, 0], [0, -2]])
    parts = reduced_correction_parts(_Y, _Q, _A, reduced, _G, bounds=_HELD, guard=_FREE.guard)
    assert_array_equal(parts.d_g[0], [0.125, -0.125])
    assert_array_equal(parts.d_g[1], [-0.25, -0.0625])
    assert_array_equal(parts.d_q[0], [-1, 0])
    assert_array_equal(parts.d_q[1], [0, 1])
    assert not parts.clipped.any()
    legacy = reduced_correction_parts(
        _Y, _Q, _A, replace(reduced, treatment_policy=None), _G, bounds=_FITTED, guard=("g",)
    )
    assert legacy.clipped.all()
    assert_array_equal(legacy.total()[0], [-1, 0])


def test_bivariate_rebuild_uses_current_independent_arm_probabilities() -> None:
    g = np.array([[0.125, 0.5, 0.5], [0.25, 0.0625, 0.5]])
    reduced = ReducedSet(
        qr=g.copy(),
        gr1=np.full_like(g, 0.125),
        gr2=np.full_like(g, np.nan),
        arms=(0.0, 1.0, 2.0),
        g_bounds=_FITTED,
        reduction="bivariate",
        treatment_policy=_FREE,
    )
    assert_array_equal(reduced_mechanism_covariate(reduced, g, bounds=_FITTED), np.ones_like(g))
    for current, expected in ((g, [4, 12]), (g + 0.125, [0, 4 / 3])):
        b = reduced_outcome_submodel(_A, reduced, bounds=(0, 1), propensity=current)
        parts = reduced_correction_parts(
            _Y, _Q, _A, reduced, current, bounds=(0, 1), guard=_FREE.guard
        )
        assert_array_equal(b.observed, [[expected[0], 0, 0], [0, expected[1], 0]])
        assert_array_equal(parts.d_q[0], [0.5 * expected[0], 0])
        assert_array_equal(parts.d_q[1], [0, -0.5 * expected[1]])
        assert_array_equal(parts.d_g[2], [-0.5, -0.5])


def test_projection_uses_term_major_columns_and_shared_fitted_gr1() -> None:
    base = _binary()
    reduced = replace(
        base,
        qr=np.stack((base.qr, -2 * base.qr), axis=2),
        gr2=np.stack((base.gr2, 3 * base.gr2), axis=2),
    )
    h = reduced_mechanism_covariate(reduced, _G, bounds=_FITTED)
    assert_array_equal(h, [[-1, 2, 2, -4], [-2, -1, 4, 2]])
    b = reduced_outcome_submodel(_A, reduced, bounds=_HELD)
    assert_array_equal(b.observed, [[-2, 0, -6, 0], [0, -2, 0, -6]])
    parts = reduced_correction_parts(_Y, _Q, _A, reduced, _G, bounds=_HELD, guard=_FREE.guard)
    assert_array_equal(parts.d_g[1], [[-0.25, 0.5], [-0.0625, 0.125]])
    assert_array_equal(parts.d_q[0], [[-1, -3], [0, 0]])


def test_real_and_hypothetical_contacts_are_distinct() -> None:
    record = ReductionFluctuation(
        reduced=_binary(),
        guard=_FREE.guard,
        bounds=_FITTED,
        epsilon=np.zeros(2),
        score=np.zeros(2),
        score_scale=np.ones(2),
        score_initial=np.zeros(2),
        treatment_policy=_FREE,
    )
    margin, count, gr = _complete_margins(None, record, _G, np.ones(2))
    assert (margin, count, gr) == (np.inf, 0, -0.25)
    row = CorrectionRow(0, 1.0, "one", "D*_g", 0, 0, 0, True, margin=margin, gr1_margin=gr)
    check = CorrectionCheck((row,), 1e-6, 1e-10, 2, 1.0, cross_fitted=False)
    assert check.truncations_active == ("g_r1",)
    assert check._truncation_count == 1
    for detail in ("short", "full"):
        summary = check.summary(detail=detail)
        assert "the reduced regression" in summary.note("cap_active").text
        assert "simulation" not in summary.lower()
        assert "theorem" not in summary.lower()
    assert "no truncation limits" in check.summary(detail="full")
    constrained = replace(_FREE, setting=_HELD, rule="constrained", treatment_bounds=_HELD)
    audit = EntryAudit(
        population="production",
        fold=None,
        arm=1.0,
        count=2,
        mass=2.0,
        before=(0.0625, 0.9375),
        after=_HELD,
        projected=1,
        projected_mass=1.0,
        reconstructed=0,
        reconstructed_mass=0.0,
        changed=1,
        changed_mass=1.0,
        lower_contacts=1,
        upper_contacts=1,
        reference_lower_contacts=1,
        reference_upper_contacts=1,
    )
    held = replace(
        record,
        treatment_policy=constrained,
        entry_audit=(
            audit,
            replace(audit, population="training", fold=0),
        ),
    )
    assert _complete_margins(None, held, _G, np.ones(2)) == (0, 1, gr)

    assert _production_contacts(held) == (True, None, False)
    held_row = replace(row, margin=0.0, initial_clipped=1, entry_contact=True)
    full = replace(check, rows=(held_row,)).summary(detail="full")
    assert "final treatment margin is 0." in full
    assert "binds on" not in full
    interior = replace(row, margin=0.25, gr1_margin=0.25)
    quiet = replace(check, rows=(interior,))
    assert "final treatment margin is 0.25" in quiet.summary(detail="full")
    assert quiet.truncations_active == ()
    assert (
        "initial treatment model"
        in replace(quiet, rows=(replace(interior, entry_contact=True),))
        .summary()
        .note("cap_active")
        .text
    )
    for cross_fitted in (False, True):
        for detail in ("short", "full"):
            summary = replace(quiet, cross_fitted=cross_fitted).summary(detail=detail)
            assert "flagged no activity" in summary
            assert "theorem" not in summary.lower()

    # The exit is interior. A production block hit a numeric limit at an earlier step.
    # A carry, zero-mass block or hypothetical reference contact alone cannot set this flag.
    block = TreatmentBlock(
        np.array([1.0, 1.0, 1.0, 0.0]), np.full(4, 0.75), np.ones((4, 1)), np.ones(4), 4, 1e-8
    )
    for increment in (0.0, 0.5):
        result = block.finish(np.array([increment]), _FITTED)
        assert result.diagnostics["upper_contacts"] == 4
        assert result.diagnostics["lower_contacts"] == 0
        assert result.diagnostics["clipped"] == (4 if increment else 0)
        step = {"population": "production", "blocks": (dict(result.diagnostics, positive_rows=4),)}
        path = replace(
            held,
            treatment_policy=replace(constrained, treatment_bounds=_FITTED, setting=_FITTED),
            entry_audit=(),
            treatment_audit=(step,),
        )
        entry, contact, clipped = _production_contacts(path)
        assert (entry, contact, clipped) == (False, True, bool(increment))
        updated = replace(interior, update_contact=contact, update_clipped=clipped)
        transient = replace(check, rows=(updated,))
        assert transient.truncations_active == ("g* during targeting",)
        assert transient.contract == "bound-active"
        for detail in ("short", "full"):
            summary = transient.summary(detail=detail)
            assert "during targeting" in summary.note("cap_active").text
            assert "theorem" not in summary.lower()
            assert "simulation" not in summary.lower()
        message = "clipped a probability" if increment else "reached a limit without clipping"
        assert message in " ".join(transient.summary(detail="full").split())
        excluded = (
            dict(step, population="training"),
            dict(step, population="evaluation"),
            {
                "population": "production",
                "blocks": ({"positive_rows": 0, "clipped": 1},),
                "groups": ({"lower_contacts": 1},),
            },
        )
        assert _production_contacts(replace(path, treatment_audit=excluded)) == (False, None, False)
