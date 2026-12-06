"""The declared design of study ``blip-projection`` (X99 plan rev 6.6, section 5).

Three parts.  The laws: every truth the plan quotes, recomputed by enumeration or quadrature
(:mod:`tests.studies.blip_projection_laws`).  The cells: each fit the declaration runs, fitted
once on the exact law laid out as weighted rows, so its limit is the population one; a
robustness cell must reach the truth, its both-wrong witness must miss, and each control's limit
must be the design number its reading is sized on.  The sizing: the pass probabilities at
R = 4,400, the control powers, the pilot path and the delta-method dispersion stops of plan 5.4
(:mod:`tests.studies.blip_projection_sizing`), each at the plan's value.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

from cleverly.longitudinal import BlipProjection
from tests import discrete_law_blip as finite
from tests.studies import blip_projection as study
from tests.studies import blip_projection_laws as laws
from tests.studies import blip_projection_sizing as sizing
from tests.studies.evidence.registry import registered
from tests.studies.repeated_sizing import (
    bias_discriminated_probability,
    bias_equivalent_probability,
    calibration_control_probability,
    calibration_pass,
)
from tests.unit._study_support import import_catboost

pytestmark = pytest.mark.xdist_group("blip_projection_design")

#: A fit on the exact law is the population fit to the GLM and targeting tolerances.
EXACT = 1e-8
#: The gap a both-wrong limit must miss a robustness row's truth by, in efficient SDs at
#: n = 4,000, before the row is evidence of double robustness (review M2).
WITNESS_GAP = 0.3


# ------------------------------------------------------------------------------- the laws


def test_the_law_p_truths_are_the_plan_numbers() -> None:
    truth = laws.truths("P")
    np.testing.assert_allclose(
        [truth[k] for k in laws.finite_names("P", (1,))], [0.0903, 0.2071], atol=1e-4
    )
    np.testing.assert_allclose(
        [truth[k] for k in laws.finite_names("P", (2,))], [0.2200, -0.0355, -0.0513], atol=1e-4
    )
    unweighted = finite.projection(laws.law("P"), 2, weight=lambda h: 1.0).real.ravel()
    np.testing.assert_allclose(unweighted, [0.1968, -0.0381, -0.0222], atol=1e-4)


def test_censoring_at_or_after_the_node_moves_no_truth() -> None:
    """P0 and Q hold P's node-2 coefficients (plan 5.2)."""
    node2 = laws.finite_names("P", (2,))
    for other in ("P0", "Q"):
        truth = laws.truths(other)
        np.testing.assert_allclose(
            [truth[k] for k in node2], [laws.truths("P")[k] for k in node2], rtol=0, atol=1e-12
        )


def test_on_s_no_weight_moves_a_coefficient() -> None:
    law = laws.law("S")
    for node in law.features:
        weighted = finite.projection(law, node).real
        flat = finite.projection(law, node, weight=lambda h: 1.0).real
        np.testing.assert_allclose(weighted, flat, rtol=0, atol=1e-12)


def test_v_reports_the_risk_at_node_3_and_k_two_levels() -> None:
    assert laws.law("V").horizons == (3,)
    assert len(laws.truths("V")) == 5
    assert len(laws.truths("K")) == 8


def test_law_n_quadrature_is_converged() -> None:
    coarse = laws.LAW_N.projections(laws.QUADRATURE_POINTS)
    fine = laws.LAW_N.projections(2 * laws.QUADRATURE_POINTS)
    for node in (1, 2):
        np.testing.assert_allclose(coarse[node], fine[node], rtol=0, atol=1e-12)


def test_law_n_censors_about_a_fifth_before_node_2() -> None:
    x, wq = np.polynomial.legendre.leggauss(laws.QUADRATURE_POINTS)
    kept = 0.0
    for w2 in (0.0, 1.0):
        pa = laws.LAW_N.a1(x, w2)
        kept += 0.25 * float(
            wq @ (pa * laws.LAW_N.c1(x, w2, 1.0) + (1 - pa) * laws.LAW_N.c1(x, w2, 0.0))
        )
    assert 0.75 < kept < 0.85, kept


def test_the_stage_b_target_reads_the_sine_a_quadratic_misses() -> None:
    """``sin(pi W1)`` leaves 39% of its variance to the best quadratic (plan 5.3, N-sl)."""
    x, wq = np.polynomial.legendre.leggauss(laws.QUADRATURE_POINTS)
    wq = wq / 2.0
    y = np.sin(np.pi * x)
    basis = np.column_stack([np.ones_like(x), x, x * x])
    coef = np.linalg.lstsq(basis * np.sqrt(wq)[:, None], y * np.sqrt(wq), rcond=None)[0]
    left = float(wq @ (y - basis @ coef) ** 2 / (wq @ (y - wq @ y) ** 2))
    assert left == pytest.approx(0.39, abs=0.005)


def test_a_finite_draw_is_a_draw_of_the_law() -> None:
    frame = laws.draw("Q", 200_000, 7)
    support, probs = laws._support_frame("Q")
    assert frame.shape[1] == support.shape[1]
    observed = float((frame["C1"] == 1.0).mean())
    kept = float(probs[support["C1"].to_numpy() == 1.0].sum())
    assert abs(observed - kept) < 5 * np.sqrt(kept * (1 - kept) / 200_000)


# ------------------------------------------------------------------- control design numbers


def test_the_ported_curve_is_the_gateaux_curve() -> None:
    full = laws.node2_curve("P")
    gateaux = np.real(finite.eif(laws.law("P"), 2))
    np.testing.assert_allclose(full, gateaux, rtol=0, atol=1e-10)


@functools.cache
def efficient_sd_p() -> np.ndarray:
    return laws.curve_sd(laws.node2_curve("P"))


def test_c_later_reports_a_tenth_of_the_spread() -> None:
    ratio = laws.curve_sd(laws.node2_curve("P", drop_later=True)) / efficient_sd_p()
    assert np.all((ratio > 0.099) & (ratio < 0.11)), ratio
    for r in ratio:
        assert calibration_control_probability(sizing.MARGINS, study.R_CONTROL, r) > 1 - 1e-12


def _standardized(bias: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return bias / (sd / np.sqrt(study.N))


def test_the_plan_c_v_number_is_the_unweighted_plug_in() -> None:
    """``design_numbers.cv_bias``: (-0.96, 0.00, +0.52) SD, the plan's 5.3 number.

    It is the plug-in of regressions on :math:`(L_2, A_1)` with no projection weight in their
    loss.  The declared fit's own limit is :data:`C_V_LIMIT_SD` (next tests), which is what the
    control's reading is sized on.
    """
    z = _standardized(laws.features_only_bias("P"), efficient_sd_p())
    np.testing.assert_allclose(z, [-0.96, 0.00, 0.52], atol=0.01)


def test_c_pre_misses_by_the_plan_bias() -> None:
    z = _standardized(laws.complete_case_bias("Q"), laws.efficient_sd("Q", 2))
    np.testing.assert_allclose(z, [-0.64, 0.03, 0.59], atol=0.01)
    _each_control_row_fails("c_pre", z, study.R_CONTROL)


# ------------------------------------------------------------------ the cells on the exact law


def exact_fit(fit_name: str, law_name: str) -> Any:
    """``study.FITS[fit_name]`` on the exact law: its learners and variant, in sample."""
    fit = study.FITS[fit_name]
    law = laws.law(law_name)
    features = finite.frame_features(law)
    nodes = sorted(features) if fit.nodes is None else list(fit.nodes)
    options: dict[str, Any] = {
        "features": {node: features[node] for node in nodes},
        "weights": study._weights(law_name),
        "weights_kind": "known",
        "n_folds": 1,
        "simultaneous": False,
        "tol": 1e-12,
        **study.LEARNERS[fit.learners](),
    }
    if law.horizons:
        options["horizons"] = list(law.horizons)
    cls: Any = BlipProjection
    if fit.stage_b:
        cls = study.StageBLearner(study.Constant())
    with warnings.catch_warnings(), study.variant(fit.variant):
        warnings.simplefilter("ignore")
        return cls(nodes, **options).fit(finite.frame(law), weights="p", **finite.fit_columns(law))


@functools.cache
def limit(fit_name: str, law_name: str) -> dict[str, float]:
    result = exact_fit(fit_name, law_name)
    return {name: float(result[name].psi) for name in result}


def _gap(fit_name: str, law_name: str) -> np.ndarray:
    truth = laws.truths(law_name)
    found = limit(fit_name, law_name)
    return np.asarray([found[k] - truth[k] for k in found])


@pytest.mark.parametrize(
    ("fit_name", "law_name"),
    [("p_cf", "P"), ("q_cf", "Q"), ("k_cf", "K"), ("s_cf", "S"), ("v_cf", "V")],
)
def test_each_calibration_cell_reaches_the_truth(fit_name: str, law_name: str) -> None:
    np.testing.assert_allclose(_gap(fit_name, law_name), 0.0, rtol=0, atol=EXACT)


@pytest.mark.parametrize(
    ("fit_name", "law_name"), [("d_q", "P"), ("d_g", "P"), ("d_pi", "Q"), ("d_r", "Q")]
)
def test_each_robustness_cell_reaches_the_truth(fit_name: str, law_name: str) -> None:
    """Double robustness: one nuisance wrong, the limit is the truth (plan 5.3, D-*)."""
    np.testing.assert_allclose(_gap(fit_name, law_name), 0.0, rtol=0, atol=EXACT)


@functools.cache
def _both_wrong(name: str) -> dict[str, float]:
    """The limit less the truth, in efficient SDs at ``n = 4000``, with both nuisances wrong.

    ``"every_pi_and_r"`` and ``"every_pi"`` are node 3's pre-node witness (re-review 2 minor
    2): every retention fit intercept-only, the node-2 retention included, which D-pi leaves
    right, with stage B intercept-only or right.
    """
    if name == "q_and_g":
        learners = {
            **study.LEARNERS["wrong_q"](),
            "treatment_learner": study.LEARNERS["wrong_g"]()["treatment_learner"],
        }
        law_name, nodes, stage_b = "P", None, False
    else:
        learners = study.LEARNERS["wrong_pi"]()
        if name.startswith("every_pi"):
            learners = {**learners, "censoring_learner": study.Constant()}
        law_name, nodes, stage_b = "Q", [2, 3], name != "every_pi"
    law = laws.law(law_name)
    features = finite.frame_features(law)
    nodes = sorted(features) if nodes is None else nodes
    cls: Any = study.StageBLearner(study.Constant()) if stage_b else BlipProjection
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cls(
            nodes,
            features={node: features[node] for node in nodes},
            weights=study._weights(law_name),
            weights_kind="known",
            n_folds=1,
            simultaneous=False,
            tol=1e-12,
            **learners,
        ).fit(finite.frame(law), weights="p", **finite.fit_columns(law))
    truth = laws.truths(law_name)
    sd = {
        key: value
        for node in nodes
        for key, value in zip(
            laws.finite_names(law_name, (node,)), laws.efficient_sd(law_name, node), strict=True
        )
    }
    return {k: (float(result[k].psi) - truth[k]) / (sd[k] / np.sqrt(study.N)) for k in result}


PARTNERS = {"d_q": "q_and_g", "d_g": "q_and_g", "d_pi": "pi_and_r", "d_r": "pi_and_r"}


@pytest.mark.parametrize("scene", sorted(PARTNERS))
def test_each_robustness_row_is_witnessed_by_its_both_wrong_gap(scene: str) -> None:
    """A row is read for double robustness exactly where both wrong miss by 0.3 SD (M2).

    Exact-law consistency is blind to a nuisance that does not enter a row: the row reaches
    its truth whichever nuisance is wrong.  The witness is the limit with both wrong, and a
    row the witness leaves within 0.3 SD is a bias check, not robustness evidence.
    """
    gaps = _both_wrong(PARTNERS[scene])
    witnessed = {key for key, gap in gaps.items() if abs(gap) >= WITNESS_GAP}
    assert study.WITNESSED[scene] == witnessed
    rows = [r for r in study.READERS if r.scene == scene]
    assert {r.keys[0] for r in rows if r.family == study.ROBUSTNESS} == witnessed
    assert all(
        r.family == study.BIAS and r.role == "positive" for r in rows if r.keys[0] not in witnessed
    )


BOTH_WRONG_SD = {
    "q_and_g": (-0.010, 0.108, -0.671, 0.267, 0.175),
    "pi_and_r": (-0.641, 0.029, 0.593, -0.002, 0.048),
}


#: The floor every both-wrong gap clears, in SDs: far above :data:`EXACT`, so a gap that
#: vanished (a dropped term) fails even where the recorded gap is small.
WITNESS_FLOOR = 1e-3


@pytest.mark.parametrize("name", sorted(BOTH_WRONG_SD))
def test_the_both_wrong_gaps(name: str) -> None:
    gaps = np.asarray(list(_both_wrong(name).values()))
    np.testing.assert_allclose(gaps, BOTH_WRONG_SD[name], atol=5e-4)
    # Re-review 2 minor 2: every D-* row's both-wrong gap is nonzero, not only within a
    # tolerance of a small recorded value.
    assert np.all(np.abs(gaps) > WITNESS_FLOOR)


def test_node_3_pre_node_double_robustness_has_a_nonzero_witness() -> None:
    """Re-review 2 minor 2: node 3's pre-node stage reads the node-2 retention too.

    D-pi's wrong retention is node 1's alone, so node 3's both-wrong gap is small (-0.002 SD on
    the intercept).  With every retention intercept-only, a right stage B keeps node 3 exact,
    and an intercept-only stage B moves both node-3 rows by more than 0.01 SD.
    """
    node3 = laws.finite_names("Q", (3,))
    right = _both_wrong("every_pi")
    wrong = _both_wrong("every_pi_and_r")
    np.testing.assert_allclose([right[k] for k in right], 0.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose([wrong[k] for k in node3], (0.021, 0.075), atol=5e-4)
    assert all(abs(wrong[k]) > 0.01 for k in node3)


#: C-V's exact limit less the truth at node 2, in efficient SDs at ``n = 4000``: the shipped
#: fit with stage A on the features alone (mutation M3).
C_V_LIMIT_SD = (-0.452, 0.064, -0.044)


def test_the_c_v_variant_misses_and_its_control_fails() -> None:
    node2 = laws.finite_names("P", (2,))
    found = limit("c_v", "P")
    truth = laws.truths("P")
    z = _standardized(np.asarray([found[k] - truth[k] for k in node2]), efficient_sd_p())
    np.testing.assert_allclose(z, C_V_LIMIT_SD, atol=5e-4)
    _each_control_row_fails("c_v", z, study.R_CONTROL)


def test_the_c_pre_variant_is_the_complete_case_projection() -> None:
    node2 = laws.finite_names("Q", (2,))
    found = limit("c_pre", "Q")
    truth = laws.truths("Q")
    np.testing.assert_allclose(
        [found[k] - truth[k] for k in node2], laws.complete_case_bias("Q"), rtol=0, atol=EXACT
    )


def test_the_c_later_variant_reports_the_dropped_curve() -> None:
    result = exact_fit("c_later", "P")
    node2 = laws.finite_names("P", (2,))
    curve = np.column_stack([result[k].influence_curve for k in node2])
    curve = curve / np.asarray(result.data.weights)[:, None]
    np.testing.assert_allclose(curve, laws.node2_curve("P", drop_later=True), rtol=0, atol=1e-8)
    assert np.max(np.abs(_gap("c_later", "P"))) < EXACT


#: C-untargeted's exact limit less the truth at node 2, in efficient SDs at ``n = 4000``: the
#: intercept-only outcome regressions carried forward with no fluctuation at any node.
C_UNTARGETED_LIMIT_SD = (-0.789, 0.711, 1.035)


def test_c_untargeted_misses_and_its_rows_fail() -> None:
    node2 = laws.finite_names("P", (2,))
    truth = laws.truths("P")
    found = limit("c_untargeted", "P")
    z = _standardized(np.asarray([found[k] - truth[k] for k in node2]), efficient_sd_p())
    np.testing.assert_allclose(z, C_UNTARGETED_LIMIT_SD, atol=5e-4)
    _each_control_row_fails("c_untargeted", z, study.R_UNTARGETED)
    # The rows clear the margin even at an own SD 10% above the efficient one (minor 6).
    _each_control_row_fails("c_untargeted", z / 1.10, study.R_UNTARGETED)


def _each_control_row_fails(scene: str, z: np.ndarray, replicates: int) -> None:
    rows = _rows(scene)
    assert rows
    for reader in rows:
        assert study.SCENES[scene].replicates == replicates
        gap = float(z[reader_index(reader)])
        assert bias_discriminated_probability(sizing.MARGINS, gap, replicates) >= 0.99, (
            reader.cell,
            gap,
        )


# ---------------------------------------------------------------------------- the sizing


def test_the_family_passes_at_the_plan_probabilities() -> None:
    assert sizing.family_pass(3_600) == pytest.approx(0.885, abs=5e-4)
    assert sizing.family_pass(4_000) == pytest.approx(0.957, abs=5e-4)
    assert sizing.family_pass(4_400) == pytest.approx(0.985, abs=5e-4)
    assert sizing.family_pass(4_400, sizing.shipped_spread(4_400)) == pytest.approx(0.997, abs=5e-4)
    assert sizing.family_pass(sizing.R_CAL) >= 0.95


def test_the_se_half_at_the_shipped_spread_is_calibration_pass() -> None:
    for replicates in (2_400, 4_400):
        mine = sizing.row_pass(replicates, 1.0, sizing.shipped_spread(replicates))
        shipped = float(calibration_pass(sizing.MARGINS, replicates, np.asarray([1.0]))[0])
        assert mine == pytest.approx(shipped, rel=1e-9)


def test_the_anchor_reproduces_the_guide_point() -> None:
    """``c = 0.572`` gives the SE-ratio half 0.95 at R = 2,400 (``guide/studies.md``)."""
    assert sizing.se_row_pass(2_400) == pytest.approx(0.95, abs=0.002)


def test_the_calibration_rows_are_the_declared_ones() -> None:
    for scene, rows in sizing.CALIBRATION_ROWS.items():
        assert len(study.keys_of(scene)) == rows, scene
    assert sizing.SE_ROWS == 42 and sizing.JOINT_ROWS == 7
    assert sizing.CONFIRMATION_LEGS == 91


def test_the_tolerance_limits() -> None:
    found = sizing.tolerance_limits()
    assert found[5] == pytest.approx(0.783, abs=5e-4)
    assert found[3] == pytest.approx(0.835, abs=5e-4)
    assert found[1] == pytest.approx(0.986, abs=5e-4)


def test_the_pooled_stop_is_the_family_root() -> None:
    from scipy.optimize import brentq

    root = brentq(lambda c: sizing.family_pass(sizing.R_CAL, c) - 0.95, 0.5, 0.8)
    assert root == pytest.approx(0.63873, abs=5e-5)
    assert round(root, 4) == sizing.C_STOP


def test_the_pilot_path_extends_every_cell() -> None:
    path = sizing.pilot_path()
    for k, (pilot, extended) in path.items():
        assert pilot >= 0.98, (k, pilot)
        assert 0.5 <= extended <= 0.85, (k, extended)


def test_the_confirmation_rates() -> None:
    assert sizing.family_false_confirmation() <= 0.01
    rates = sizing.confirmation_rates()
    for r, expected in ((0.97, 0.026), (0.96, 0.092), (0.95, 0.247)):
        assert rates[r]["row"] == pytest.approx(expected, abs=1e-3)
    assert rates[0.97]["joint_df5"] == pytest.approx(0.14, abs=0.005)
    assert rates[0.97]["joint_df8"] == pytest.approx(0.32, abs=0.01)
    assert rates[0.95]["joint_df8"] == pytest.approx(0.97, abs=0.005)


def test_the_dispersion_stops_are_rare_at_the_anchor() -> None:
    """Plan 5.4 step 4: combined bound at most 0.01 at c = 0.572, pooled at the boundary."""
    rates = sizing.dispersion_step()
    anchor = rates["c=0.572, correlated"]
    assert anchor["pilots"] == 4_000
    assert anchor["either_upper"] <= 0.01
    boundary = rates["c=0.6387 (boundary), correlated"]
    assert boundary["pilots"] == 2_000
    assert boundary["pooled_upper"] <= 0.01
    # The rates beyond the boundary are reported, not asserted.
    for name in ("c=0.70, correlated", "c=0.75, correlated"):
        print(name, {k: round(v, 4) for k, v in rates[name].items()})


def test_the_stop_reads_the_delta_method_influence() -> None:
    """The pooled ``c`` of normal estimates with exact SEs is about 0.5, the normal value."""
    rng = np.random.default_rng(3)
    theta = rng.normal(0.0, 1.0, (sizing.R_EXTENDED, 4))
    se = np.ones_like(theta)
    c_hat, _, per_row, pooled, _ = sizing.stop_rule(theta, se)
    assert c_hat == pytest.approx(0.5, abs=0.05)
    assert not pooled
    assert per_row.shape == (4,)


def test_the_robustness_rows_pass_when_consistent() -> None:
    """R = 4,400 reads a bias to about 0.04 SD; a consistent row passes with 0.999."""
    half = float(norm.ppf(0.995)) / np.sqrt(study.R_ROBUST)
    assert half == pytest.approx(0.039, abs=0.001)
    assert bias_equivalent_probability(sizing.MARGINS, 0.0, study.R_ROBUST) > 0.999


def _control_gaps(scene: str) -> np.ndarray:
    """A bias control's node-2 limit less the truth, in efficient SDs at ``n = 4000``."""
    if scene == "c_pre":
        return _standardized(laws.complete_case_bias("Q"), laws.efficient_sd("Q", 2))
    found, truth = limit(scene, "P"), laws.truths("P")
    node2 = laws.finite_names("P", (2,))
    return _standardized(np.asarray([found[k] - truth[k] for k in node2]), efficient_sd_p())


def gated_pass_probabilities() -> dict[str, float]:
    """The designed pass probability of every gated reading at its declared R, by kind.

    Each row at its design value: a calibration row at :math:`r = 1` and the anchor ``c``, a
    joint row at coverage 0.95, a robustness or positive bias row at zero bias (its exact
    limit is the truth), a control at its exact limit, and the primary's five estimands at
    zero bias.  Rows are taken as independent.
    """
    margins = sizing.MARGINS
    calibration = [
        r for r in study.READERS if r.family == study.CALIBRATION and r.role == "positive"
    ]
    joint = [r for r in study.READERS if r.family == study.JOINT and r.role == "positive"]
    out = {
        "calibration": sizing.row_pass(sizing.R_CAL) ** len(calibration),
        "joint": sizing.joint_half(sizing.R_CAL) ** len(joint),
    }
    equivalent = {"robustness": 1.0, "bias_positive": 1.0, "bias_control": 1.0}
    for reader in study.READERS:
        replicates = study.SCENES[reader.scene].replicates
        if reader.family == study.ROBUSTNESS:
            equivalent["robustness"] *= float(bias_equivalent_probability(margins, 0.0, replicates))
        elif reader.family == study.BIAS and reader.role == "positive":
            equivalent["bias_positive"] *= float(
                bias_equivalent_probability(margins, 0.0, replicates)
            )
        elif reader.family == study.BIAS:
            gap = float(_control_gaps(reader.scene)[reader_index(reader)])
            equivalent["bias_control"] *= bias_discriminated_probability(margins, gap, replicates)
    out |= equivalent
    ratios = laws.curve_sd(laws.node2_curve("P", drop_later=True)) / efficient_sd_p()
    out["se_control"] = float(
        np.prod([calibration_control_probability(margins, study.R_CONTROL, r) for r in ratios])
    )
    out["primary"] = float(
        bias_equivalent_probability(margins, 0.0, study.PRIMARY_REPLICATES)
    ) ** len(study.PRIMARY.keys())
    return out


def test_the_whole_study_passes_at_its_design_values() -> None:
    """Review B1: the product over every gated reading is at least 0.95.

    At R = 1,000 the primary's five estimands and SNM-P0's three paired rows passed an exact
    estimator with 0.44 each; at R = 4,400 each passes with 0.99995.
    """
    probabilities = gated_pass_probabilities()
    assert probabilities["primary"] > 0.9997
    assert probabilities["bias_positive"] > 0.999
    assert probabilities["bias_control"] > 0.999
    assert float(np.prod(list(probabilities.values()))) >= 0.95, probabilities
    # The old sizes fail: one row at R = 1,000 and zero bias passes with 0.44.
    assert bias_equivalent_probability(sizing.MARGINS, 0.0, 1_000) == pytest.approx(0.442, abs=1e-3)


# ------------------------------------------------------------------------- the declaration


def _rows(scene: str) -> list[study.Reader]:
    return [r for r in study.READERS if r.scene == scene and r.kind == "estimate"]


def reader_index(reader: study.Reader) -> int:
    """The row's position among the node-2 coefficients (the same names on P and Q)."""
    return laws.finite_names("P", (2,)).index(reader.keys[0])


EXPECTED_ROWS = {
    # family -> scene -> rows (plan 5.3, review M2 and minor 3)
    study.CALIBRATION: {
        "p_cf": 5,
        "p_is": 5,
        "q_cf": 7,
        "k_cf": 8,
        "s_cf": 7,
        "snm_s": 7,
        "v_cf": 5,
        "n_sl": 5,
        "c_later": 3,
    },
    study.JOINT: dict.fromkeys(study.CALIBRATION_SCENES, 1),
    study.ROBUSTNESS: {"d_q": 1, "d_g": 1, "d_pi": 2, "d_r": 2},
    study.BIAS: {
        "d_q": 4,
        "d_g": 4,
        "d_pi": 3,
        "d_r": 3,
        "c_pre": 2,
        "c_v": 1,
        "c_untargeted": 3,
        "p0_paired": 3,
    },
    study.RELATED: {"snm_s": 7, "snm_p0": 3},
}


def test_every_plan_cell_is_declared_with_its_rows() -> None:
    counted: dict[str, dict[str, int]] = {}
    for reader in study.READERS:
        family = counted.setdefault(reader.family, {})
        family[reader.scene] = family.get(reader.scene, 0) + 1
    assert counted == EXPECTED_ROWS


def test_the_cell_names_are_unique() -> None:
    names = [(r.family, r.cell) for r in study.READERS]
    assert len(names) == len(set(names))


def test_the_replicate_counts() -> None:
    for scene in (*study.CALIBRATION_SCENES, "snm_s"):
        assert study.SCENES[scene].replicates == 4_400
    for scene in ("d_q", "d_g", "d_pi", "d_r", "snm_p0", "p0_paired"):
        assert study.SCENES[scene].replicates == 4_400
    for scene in ("c_later", "c_pre", "c_v", "l_1000", "l_2000"):
        assert study.SCENES[scene].replicates == 1_000
    assert study.SCENES["c_untargeted"].replicates == 2_000
    assert study.STUDY.replicates == study.PRIMARY_REPLICATES == 4_400
    assert {s.n for s in study.SCENES.values() if not s.reporting} == {study.N, study.N_LARGE}
    large = tuple(name for name, s in study.SCENES.items() if s.n == study.N_LARGE)
    assert sorted(large) == sorted(study.LARGE_SCENES)
    assert study.N_LARGE == 16_000


def test_the_size_rule_moves_exactly_the_large_scenes() -> None:
    """Re-review 2 major 2: one written rule, applied to every calibration cell.

    On the extended pilot at n = 4,000 the rule flags a row of Q-cf and of V-cf and of no other
    gated cell; at 16,000 (each cell's ``vdiag`` size diagnostic) it flags none.
    """
    import pandas as pd

    from tests.studies import blip_projection_properties as properties

    extended = properties.size_rule(pd.read_csv(PILOT / "extpilot-rows.csv.gz"))
    gated = extended.loc[~extended["scene"].isin(study.REPORTING_CALIBRATION)]
    assert set(gated.loc[gated["flagged"], "scene"]) == set(study.LARGE_SCENES)
    for scene in study.LARGE_SCENES:
        larger = properties.size_rule(pd.read_csv(PILOT / f"{scene}-n{study.N_LARGE}-rows.csv.gz"))
        assert len(larger) and not larger["flagged"].any(), scene


def test_every_stream_is_its_own() -> None:
    """Every source scene, stage and record draws and folds on a seed of its own (nit 2).

    A paired scene (SNM-S, SNM-P0's paired fit) reads its source's stream by design; the
    ladder's record and the primary's replicate seeds are disjoint from every property stream.
    Disjointness is by label hashing: across the run's roughly 1.1e5 sample and fit seeds,
    32-bit seeds can still coincide (about 1.5 pairs expected), which is harmless because a
    coincidence across cells joins two independent readings.  This checks replicates 0 and 1.
    """
    from tests.studies import blip_projection_ladder as ladder
    from tests.studies.evidence.seeds import replicate_seed

    sources = sorted({scene.source for scene in study.SCENES.values()})
    seeds = [
        seeder(scene, replicate, stage, record)
        for seeder in (study.sample_seed, study.fit_seed)
        for record in (study.STUDY, ladder.STUDY)
        for scene in sources
        for stage in study.STAGES
        for replicate in (0, 1)
    ]
    seeds += [
        replicate_seed(record, scenario, replicate)
        for record, scenario in (
            (study.STUDY, study.PRIMARY_SCENARIO),
            (ladder.STUDY, ladder.PRIMARY.scenario),
        )
        for replicate in (0, 1)
    ]
    assert len(set(seeds)) == len(seeds)
    for paired, source in (("snm_s", "s_cf"), ("p0_paired", "snm_p0")):
        assert study.SCENES[paired].source == source
        assert study.sample_seed(paired, 3) == study.sample_seed(source, 3)
        assert study.fit_seed(paired, 3) == study.fit_seed(source, 3)


def test_the_paired_scenes_fit_their_pair_in_a_key_of_their_own() -> None:
    """A failed ``StructuralNestedMean`` fit costs SNM-S's key, never S-cf's (minor 3)."""
    assert study.SCENES["s_cf"].fits == ("s_cf",)
    assert study.SCENES["snm_s"].fits == ("snm_s", "s_cf")
    assert study.SCENES["snm_p0"].fits == ("snm_p0",)
    assert study.SCENES["p0_paired"].fits == ("p0_paired",)
    assert all(r.scene == "snm_s" for r in study.READERS if r.fit == "snm_s")


def test_every_declared_truth_binds_to_its_law() -> None:
    for cell in study.declared_cells():
        reader = next(r for r in study.READERS if r.family == cell.property and r.cell == cell.cell)
        assert cell.dgp.truth()[cell.estimand] == pytest.approx(study.reader_truth(reader), abs=0)
    wald = [c.dgp.name for c in study.declared_cells() if c.estimand == "wald"]
    assert len(wald) == len(set(wald)) == 7


def test_the_snm_p0_rows_read_the_structural_limit() -> None:
    truths = study.scene_truths("snm_p0")
    for reader in study.READERS:
        if reader.fit == "snm_p0":
            key = reader.truth_of
            assert key is not None and key.startswith("blip[")
            projection = laws.truths("P0")[reader.keys[0].replace("blip[", "blip_projection[")]
            # The structural limit is off the projection on P0: the gap is the reported quantity.
            assert truths[key] != projection


def test_the_learned_cells_fit_the_study_super_learner_at_five_folds() -> None:
    assert study.N_LEARNERS == "study_super_learner"
    assert study.LEARNED_FOLDS == 5
    assert study.FITS["n_sl"].learners == "learned"
    assert {study.SCENES[s].fits for s in ("n_sl", "l_1000", "l_2000")} == {("n_sl",)}
    learners = study.LEARNERS["learned"]()
    assert set(learners) == {
        "outcome_learner",
        "treatment_learner",
        "censoring_learner",
        "pseudo_learner",
    }
    assert all(type(value).__name__ == "SuperLearner" for value in learners.values())
    # Review M3: a squared-term GLM beside the main terms, and the early-stopped CatBoost
    # booster of Eric's guidance (2026-11-30), one thread, a few hundred iterations at most.
    assert study.BOOSTER == "catboost"

    def members(name: str) -> list[str]:
        return [
            type(m.steps[0][1] if hasattr(m, "steps") else m).__name__
            for m in learners[name].library
        ]

    assert members("treatment_learner") == ["GLM", "SquaresOfContinuous", "EarlyStoppedCatBoost"]
    assert members("pseudo_learner") == [
        "GLM",
        "SquaresOfContinuous",
        "SplineTransformer",
        "EarlyStoppedCatBoost",
    ]
    booster = learners["outcome_learner"].library[-1]
    assert 2 <= booster.depth <= 4 and booster.iterations <= 500 and booster.patience > 0


def test_the_study_extra_stays_out_of_dev_and_its_job_requires_it() -> None:
    """Re-review 2 minor 3: catboost caps numpy and pandas, so ``dev`` must not pull it.

    The ``study-tests`` CI job installs the locked extra and runs the ``study``-marked tests
    with ``CLEVERLY_REQUIRE_STUDY=1``, and the ``tests`` verdict waits for it.
    """
    import tomllib

    project = tomllib.loads((study.ROOT / "pyproject.toml").read_text())
    extras = project["project"]["optional-dependencies"]
    assert any(item.startswith("catboost") for item in extras["study"])
    assert not any("study" in item or "catboost" in item for item in extras["dev"])
    markers = project["tool"]["pytest"]["ini_options"]["markers"]
    assert any(marker.startswith("study:") for marker in markers)
    workflow = (study.ROOT / ".github" / "workflows" / "ci.yml").read_text()
    job = workflow.split("\n  study-tests:", 1)[1].split("\n  # ", 1)[0]
    assert "extra: dev study" in job and "-m study" in job
    assert 'CLEVERLY_REQUIRE_STUDY: "1"' in job
    verdict = workflow.split("\n  tests-verdict:", 1)[1].split("\n  # ", 1)[0]
    assert "study-tests" in verdict


@pytest.mark.study
def test_the_catboost_member_stops_early_on_its_held_out_split() -> None:
    """The ``study`` extra's learner; the ``study-tests`` CI job requires it, others may skip."""
    import_catboost()
    rng = np.random.default_rng(4)
    w = rng.uniform(-1.0, 1.0, (2_000, 2))
    p = 1.0 / (1.0 + np.exp(-(0.5 * w[:, 0] - w[:, 0] ** 2)))
    a = (rng.uniform(size=2_000) < p).astype(float)
    weight = 1.0 + 0.5 * (w[:, 1] > 0)
    classifier = study.EarlyStoppedCatBoost("classifier", random_state=1).fit(w, a, weight)
    assert classifier.model_.get_params()["thread_count"] == 1
    assert 0 < classifier.best_iteration_ < classifier.iterations - 1
    probability = classifier.predict_proba(w)[:, 1]
    assert np.all((probability > 0) & (probability < 1))
    assert np.sqrt(np.mean((probability - p) ** 2)) < 0.08
    regressor = study.EarlyStoppedCatBoost("regressor", random_state=1).fit(w, p)
    assert np.sqrt(np.mean((regressor.predict(w) - p) ** 2)) < 0.03
    # A class of one member: the split falls back to unstratified and keeps it in training.
    rare = np.zeros(len(a))
    rare[7] = 1.0
    single = study.EarlyStoppedCatBoost("classifier", random_state=1).fit(w, rare)
    np.testing.assert_array_equal(single.classes_, [0.0, 1.0])


PILOT = study.ROOT / "tests" / "studies" / "blip_projection_pilot"


def test_law_n_stage_b_target_averages_to_the_node_2_moments() -> None:
    """The closed-form stage-B target: its mean is (b, M), and b solves to node 2's truth."""
    x, wq = np.polynomial.legendre.leggauss(laws.QUADRATURE_POINTS)
    law_n = laws.LAW_N
    moments = np.zeros(9)
    for w2 in (0.0, 1.0):
        for a1 in (0.0, 1.0):
            pa = law_n.a1(x, w2) if a1 else 1.0 - law_n.a1(x, w2)
            target = study.stage_b_target(x, np.full_like(x, w2), np.full_like(x, a1))
            moments += (wq / 2.0 * 0.5 * pa) @ target
    gram = np.zeros((3, 3))
    gram[np.triu_indices(3)] = moments[3:]
    gram = gram + np.triu(gram, 1).T
    np.testing.assert_allclose(gram, study._law_n_grams()[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.solve(gram, moments[:3]), law_n.projections()[2], rtol=0, atol=1e-12
    )


@functools.cache
def _cheap_law_n_errors(swap: str) -> dict[str, float]:
    """:func:`study.nuisance_errors` of one cheap law-N fit (GLM learners, two folds).

    ``swap`` replaces one nuisance with the intercept-only :class:`Constant`: ``"none"``,
    ``"treatment"`` (every mechanism of ``A``) or ``"stage_b"`` (stage B alone, as D-R).
    """
    from cleverly.learners import GLM

    Constant = study.Constant
    learners = {
        "outcome_learner": GLM(interactions=2),
        "treatment_learner": Constant() if swap == "treatment" else GLM(),
        "censoring_learner": GLM(),
        "pseudo_learner": GLM(interactions=2),
    }
    frame = laws.draw("N", 2_000, 11)
    cls: Any = study.StageBLearner(Constant()) if swap == "stage_b" else BlipProjection
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cls(
            [1, 2],
            features=study._features("N"),
            weights=study._weights("N"),
            weights_kind="known",
            n_folds=2,
            simultaneous=False,
            random_state=5,
            **learners,
        ).fit(frame, **study._columns("N"))
    return study.nuisance_errors(result, frame)


def test_the_law_n_oracle_reproduces_every_nuisance_exactly() -> None:
    """Plan 5.5's paired oracle: on a law-N draw every nuisance column reads zero.

    The oracle reads each nuisance from its design's width and, for a regimen's fit, from the
    training rows' observed treatments; a column order or a regimen it misread would leave a
    nonzero error here.
    """
    frame = laws.draw("N", 2_000, 13)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = BlipProjection(
            [1, 2],
            features=study._features("N"),
            weights=study._weights("N"),
            weights_kind="known",
            n_folds=study.LEARNED_FOLDS,
            simultaneous=False,
            random_state=3,
            **study.oracle_learners(frame),
        ).fit(frame, **study._columns("N"))
    errors = study.nuisance_errors(result, frame)
    assert set(errors) == set(study.NUISANCE_COLUMNS)
    assert max(errors.values()) < 1e-10


def test_n_sl_nuisance_columns_read_the_node_they_name() -> None:
    """Re-review 2 major 1: every column is recorded, and each moves with its own nuisance.

    Swapping a nuisance for an intercept-only fit moves the columns of that nuisance and no
    other: the mechanisms (node 1's ``A1`` and ``A2``, node 2's own ``A2``) and stage B's
    ``b`` part, which carries the targeted blip, move with the treatment learner; stage B's
    columns alone move with stage B's.  The outcome regressions of both nodes and the
    retention hold to rounding in both swaps.  Node 1's and node 2's ``A2`` mechanisms fit the
    same retained rows on the shared outer split, so a deterministic learner gives them the same
    error; the columns stay separate because a learner with its own randomness need not.
    """
    base = _cheap_law_n_errors("none")
    assert set(base) == set(study.NUISANCE_COLUMNS)
    assert all(np.isfinite(value) and 0.0 < value < 1.0 for value in base.values())
    held = ("rmse_retention_n1", "rmse_outcome_n1_a0", "rmse_outcome_n2_a1", "rmse_outcome_n2_a0")
    treatment = _cheap_law_n_errors("treatment")
    for column in ("rmse_g1_n1", "rmse_g2_n1", "rmse_g2_n2"):
        assert treatment[column] > base[column] + 0.02, column
    for column in (*held, "rmse_stage_b_n2_m"):
        assert treatment[column] == pytest.approx(base[column], rel=1e-9), column
    stage_b = _cheap_law_n_errors("stage_b")
    for column in ("rmse_stage_b_n2_b", "rmse_stage_b_n2_m"):
        assert stage_b[column] > base[column] + 0.01, column
    for column in (*held, "rmse_g1_n1", "rmse_g2_n1", "rmse_g2_n2"):
        assert stage_b[column] == pytest.approx(base[column], rel=1e-9), column


def test_the_learned_bound_is_recomputed_from_its_committed_fits() -> None:
    """Review M3's restored bound: recomputed from the committed N-sl timing fits.

    The record is a design check, not a gate: ``holds`` false says the Cauchy-Schwarz product
    bound cannot vouch for the rate regime at n = 4,000, and N-sl's red reading then rests on
    its pilot's measured bias and each replicate's nuisance columns.
    """
    import json

    import pandas as pd

    recorded = json.loads((PILOT / "learned-bound.json").read_text(encoding="utf-8"))
    fits = pd.read_csv(PILOT / "learned-smoke.csv")
    again = study.learned_bound(fits)
    assert recorded["booster"] == study.BOOSTER and recorded["learned_folds"] == study.LEARNED_FOLDS
    assert recorded["fits"] == again["fits"] >= 2
    for key in ("nuisance_rmse", "mean_se", "bound_sd"):
        assert recorded[key] == pytest.approx(again[key], rel=1e-9)
    assert recorded["holds"] == again["holds"]
    assert set(study.NUISANCE_COLUMNS) <= set(fits.columns)


def test_every_role_reads_its_shipped_kind() -> None:
    for reader in study.READERS:
        if reader.family == study.CALIBRATION and reader.role == "positive":
            assert reader.cell.rsplit("__", 1)[-1] in study.CALIBRATION_SCENES
        if reader.scene == "c_later":
            assert reader.family == study.CALIBRATION and reader.role == "control"
            assert reader.cell.endswith(f"__{study.CURVE_CONTROL}")
        if reader.family == study.RELATED:
            assert reader.role == "diagnostic"


def test_p_is_is_a_reporting_cell_with_its_reason() -> None:
    """Review M1's decision: P-is's rows publish with no verdict, and the reason is declared."""
    assert set(study.REPORTING_CALIBRATION) == {"p_is"}
    assert "in-sample" in study.REPORTING_CALIBRATION["p_is"]
    rows = [r for r in study.READERS if r.scene == "p_is"]
    assert len(rows) == 6 and all(r.role == "diagnostic" for r in rows)
    assert "in_sample" in study.RED_READING
    gated = [
        r
        for r in study.READERS
        if r.family == study.CALIBRATION
        and r.role == "positive"
        and r.scene in study.CALIBRATION_SCENES
    ]
    assert len(gated) == sizing.SE_ROWS - 5


def test_the_study_is_registered_with_its_ladder() -> None:
    from tests.studies import blip_projection_ladder as ladder

    slugs = {record.slug for record in registered()}
    assert {study.STUDY.slug, ladder.STUDY.slug} <= slugs
    assert study.STUDY.margins.standardized_bias == 0.10
    assert study.STUDY.reference is None
