"""The mediation engine on the finite law: exact truth, exact influence curve, mutation controls.

The frame of :mod:`tests.discrete_law_mediation` realises its law exactly, and
:class:`~tests.unit._mediation_support.CellMean` returns each conditional mean of that law, so
an in-sample fit with these learners runs the estimator at the true nuisances, or at the
declared wrong ones of :data:`~tests.unit._mediation_support.SHIFTS`.  At the truth the
estimate is the enumerated functional and the influence curve is its Gateaux derivative; with
one wrong nuisance, or a pair the corrected remainder of plan X5 2.4 covers, the estimate is
still exact, and each pair the remainder does not cover misses.  The mutation controls M4-M8
and M11 break one line of the engine and assert the witness that catches it.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pytest

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_targeting, mediation
from cleverly.estimators.mediation import MediationResult, MediationTMLE
from cleverly.exceptions import DataError
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import oracle_learners
from tests.unit._source_mutation import mutate

pytestmark = pytest.mark.xdist_group("mediation_exact")

#: The pairs the corrected remainder covers, and the ones it does not (plan X5 2.4).
CONSISTENT = ("", "g", "q", "h", "r", "b", "p", "gh", "gr", "qh", "qr", "hr", "hp", "rp", "bp")
FAILING = ("gq", "gb", "gp", "qb", "qp", "hb", "rb")


@functools.cache
def _law(name: str) -> law_module.MediationLaw:
    return {
        "with_z": law_module.draw,
        "no_z": law_module.no_z,
        "three_arm": law_module.three_arm,
        "iie_null": law_module.iie_null,
    }[name]()


@functools.cache
def _data(name: str) -> MediationData:
    law = _law(name)
    return MediationData.from_design(
        law.frame(),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z" if law.has_z else None,
    )


def _fit(
    name: str, wrong: str = "", *, treated: int = 1, control: int = 0, **kwargs: Any
) -> MediationResult:
    functional = "interventional" if _law(name).has_z else "natural"
    return MediationTMLE(
        functional=kwargs.pop("functional", functional),
        treated=treated,
        control=control,
        cross_fit=False,
        g_bounds=1e-6,
        **oracle_learners(wrong),
        **kwargs,
    ).fit(_data(name))


@functools.cache
def _cached(name: str, wrong: str = "", treated: int = 1, control: int = 0) -> MediationResult:
    return _fit(name, wrong, treated=treated, control=control)


def _blocks(result: MediationResult) -> np.ndarray:
    return np.array([result[name].psi for name in list(result.estimates)[:3]])


def _truth(name: str, treated: int = 1, control: int = 0) -> np.ndarray:
    blocks = ((treated, treated), (treated, control), (control, control))
    return law_module.truth(_law(name), blocks)


CASES = [
    ("with_z", 1, 0),
    ("no_z", 1, 0),
    ("iie_null", 1, 0),
    ("three_arm", 2, 0),
    ("three_arm", 1, 2),
]


@pytest.mark.parametrize(("name", "treated", "control"), CASES)
def test_estimate_is_the_enumerated_truth(name: str, treated: int, control: int) -> None:
    result = _cached(name, "", treated, control)
    np.testing.assert_allclose(_blocks(result), _truth(name, treated, control), atol=1e-12)
    assert max(result.scores.values()) < 1e-12
    assert result.inner_codes == {}
    assert any("needs cross-fitting or a Donsker class" in note for note in result.warnings)
    assert all("experimental" not in note for note in result.warnings)


@pytest.mark.parametrize(("name", "treated", "control"), CASES)
def test_effects_add_up_exactly(name: str, treated: int, control: int) -> None:
    result = _cached(name, "", treated, control)
    direct, indirect, total = list(result.estimates)[3:]
    assert result[direct].psi + result[indirect].psi == pytest.approx(result[total].psi, abs=1e-15)
    np.testing.assert_allclose(
        result[direct].influence_curve + result[indirect].influence_curve,
        result[total].influence_curve,
        rtol=0,
        atol=4 * np.spacing(np.max(np.abs(result[total].influence_curve))),
    )


def test_iie_is_zero_on_the_iie_null_law() -> None:
    assert _cached("iie_null")["iie"].psi == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(("name", "treated", "control"), CASES)
def test_influence_curve_is_the_gateaux_derivative(name: str, treated: int, control: int) -> None:
    law = _law(name)
    result = _cached(name, "", treated, control)
    cells = np.repeat(np.arange(len(law.support)), [law.counts[cell] for cell in law.support])
    blocks = ((treated, treated), (treated, control), (control, control))
    for estimate, block in zip(list(result.estimates)[:3], blocks, strict=True):
        expected = law_module.gateaux(law, *block).ravel()[cells]
        np.testing.assert_allclose(result[estimate].influence_curve, expected, atol=1e-10)


#: Fits whose q and b tilts move, so a term of the influence curve that reads an untilted
#: nuisance leaves its mean off zero (review 1, major 1).
OFF_TRUTH = ("qb", "gb", "hb")


@pytest.mark.parametrize("wrong", OFF_TRUTH)
def test_the_targeted_influence_curve_is_centred_off_the_truth(wrong: str) -> None:
    """``P_n D = 0`` at the targeted nuisances, for every block and effect."""
    result = _cached("with_z", wrong)
    assert max(abs(t.coefficients).max() for t in result.targeting.tilts.values()) > 1e-3
    for name, estimate in result.estimates.items():
        assert abs(float(np.mean(estimate.influence_curve))) < 1e-10, name


def _uncentred(monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> float:
    mutate(monkeypatch, _mediation_targeting, mediation, "target_static", [(old, new)])
    return max(
        abs(float(np.mean(_fit("with_z", wrong)[name].influence_curve)))
        for wrong in OFF_TRUTH
        for name in ("ey_med[a=1,m=1]", "ey_med[a=1,m=0]", "ey_med[a=0,m=0]")
    )


def test_an_untilted_confounder_in_the_z_term_is_not_centred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        _uncentred(
            monkeypatch, "* (z_obs - tilted.q[:, treated])", "* (z_obs - view.q[:, treated])"
        )
        > 1e-4
    )


def test_an_untilted_outcome_regression_in_the_b_term_is_not_centred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        _uncentred(
            monkeypatch,
            "h_y * (outcome - b_tilde_obs)",
            "h_y * (outcome - view.b[rows, index, level])",
        )
        > 1e-4
    )


@pytest.mark.parametrize("wrong", CONSISTENT)
def test_covered_nuisance_errors_leave_the_estimate_exact(wrong: str) -> None:
    np.testing.assert_allclose(_blocks(_cached("with_z", wrong)), _truth("with_z"), atol=1e-12)


@pytest.mark.parametrize("wrong", FAILING)
def test_uncovered_pairs_miss_the_truth(wrong: str) -> None:
    error = np.abs(_blocks(_cached("with_z", wrong)) - _truth("with_z"))
    assert error.max() > 1e-4


def test_natural_and_interventional_agree_without_a_confounder() -> None:
    natural = _cached("no_z")
    interventional = _fit("no_z", functional="interventional")
    np.testing.assert_array_equal(_blocks(natural), _blocks(interventional))
    assert list(natural.estimates)[3:] == ["nde", "nie", "nte"]


# ---------------------------------------------------------------- mutation controls


def test_m4_swapped_polarity_misses_the_asymmetric_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """M4: the ``(a', a*)`` polarity of the cross-world block swapped."""
    shipped = _blocks(_cached("with_z"))[1]
    mutate(
        monkeypatch,
        mediation,
        MediationTMLE,
        "fit",
        [("(treated, control), (control, control))", "(control, treated), (control, control))")],
    )
    mutated = _blocks(_fit("with_z"))[1]
    truth = _truth("with_z")[1]
    assert shipped == pytest.approx(truth, abs=1e-12)
    assert abs(mutated - truth) > 1e-3


def test_m5_counterfactual_z_in_the_outcome_weight_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5: each block's ``b`` weight ``H_Y`` read at the other confounder level."""
    mutate(
        monkeypatch,
        _mediation_targeting,
        _mediation_targeting,
        "_weighted_tilts",
        [
            (
                "h_y = clever.y(treated, control, obs.treatment, obs.z, q_k)",
                "h_y = clever.y(treated, control, obs.treatment, 1 - obs.z, q_k)",
            )
        ],
    )
    with pytest.raises(DataError, match="final b"):
        _fit("with_z", "b")


def test_m6_an_unsigned_confounder_column_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """M6: the ``q`` column ``1{A = a'}`` without ``sign(du)``, weight ``|H_Z|`` kept.

    The witness needs a ``du`` of both signs, which the perturbed ``b`` gives, and a wrong
    ``q``: at the true ``q`` both scores vanish along any column.  The mutated tilt then
    solves ``sum |H_Z| (Z - q)`` instead of ``sum H_Z (Z - q)``.
    """
    _fit("with_z", "qb")
    du = _cached("with_z", "qb").nuisance.oof_du
    assert (du > 0).any(axis=0).all()
    assert (du < 0).any(axis=0)[:2].all()
    mutate(
        monkeypatch,
        _mediation_targeting,
        _mediation_targeting,
        "_q_direction",
        [("return np.sign(du)", "return np.ones_like(du)")],
    )
    _fit("with_z", "b")
    with pytest.raises(DataError, match="final q"):
        _fit("with_z", "qb")


def test_m7_influence_curve_with_another_u_is_not_centred(monkeypatch: pytest.MonkeyPatch) -> None:
    """M7: the influence curve's confounder term reads the unregressed ``b`` difference."""
    shipped = _cached("with_z")
    mutate(
        monkeypatch,
        _mediation_targeting,
        mediation,
        "target_static",
        [
            (
                "* nuisance.oof_du[:, k]\n                * (z_obs",
                "* (tilted.b[:, treated, 1] - tilted.b[:, treated, 0])\n                * (z_obs",
            )
        ],
    )
    mutated = _fit("with_z")
    for name in list(shipped.estimates)[:2]:
        assert abs(float(np.mean(shipped[name].influence_curve))) < 1e-12
        assert abs(float(np.mean(mutated[name].influence_curve))) > 1e-4


def test_m8_outcome_tilt_before_the_confounder_tilt_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M8: each block's ``b`` weight read at the untilted ``q``, the order ``b`` then ``q``."""
    mutate(
        monkeypatch,
        _mediation_targeting,
        _mediation_targeting,
        "_weighted_tilts",
        [
            (
                "h_y = clever.y(treated, control, obs.treatment, obs.z, q_k)",
                "h_y = clever.y(treated, control, obs.treatment, obs.z, view.q)",
            )
        ],
    )
    # With q or b true the b score is solved along any column, so the order cannot matter.
    _fit("with_z", "q")
    with pytest.raises(DataError, match="final b"):
        _fit("with_z", "qb")


def test_m11_stabilized_influence_curve_moves_the_standard_error_off_the_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M11: the ``v`` term of the influence curve stabilized by its weight's mean."""
    shipped = {wrong: _cached("with_z", wrong) for wrong in ("", "g")}
    mutate(
        monkeypatch,
        _mediation_targeting,
        mediation,
        "target_static",
        [
            (
                "+ clever_v * (pseudo - v_star)",
                "+ clever_v / np.average(clever_v, weights=weights) * (pseudo - v_star)",
            )
        ],
    )
    mutated = {wrong: _fit("with_z", wrong) for wrong in ("", "g")}
    name = "ey_med[a=1,m=0]"
    assert mutated[""][name].std_error == pytest.approx(shipped[""][name].std_error, rel=1e-10)
    moved = abs(mutated["g"][name].std_error / shipped["g"][name].std_error - 1.0)
    assert moved > 1e-4


def test_two_models_flagged_on_calibration_share_one_note() -> None:
    """A cross-fitted fit with two miscalibrated models summarises its model checks.

    The wrong h and b both raise a calibration finding, and a summary holds one note per code,
    so the two findings join into one note that keeps both texts.
    """
    result = MediationTMLE(
        functional="natural",
        treated=1,
        control=0,
        cross_fit=True,
        n_folds=5,
        random_state=0,
        g_bounds=1e-6,
        **oracle_learners("hb"),
    ).fit(_data("no_z"))
    check = result.diagnostics.nuisance_models()
    findings = [item for item in check._findings() if item.code == "calibration_finding"]
    assert len(findings) == 2
    notes = [item for item in check.summary().notes if item.code == "calibration_finding"]
    assert len(notes) == 1
    assert notes[0].text.count("Review the learner") == 2
    result.validate().summary()
