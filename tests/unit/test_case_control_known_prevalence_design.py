"""The declared constants of ``case-control-known-prevalence`` (X7 study S2), recomputed.

Each number here was fixed before any declared run. The quadrature constants are recomputed and
checked against an independent Monte Carlo over the population; the predicted readings of the
controls are computed from the exact law. The checks that read the sizing pilot
(``tests/studies/case_control_known_prevalence_pilot.csv``) skip until the pilot has run. The
declared seeds are only computed, never drawn from.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from cleverly import CaseControl
from cleverly._design_width import _WIDE_OPENING
from cleverly._support import point_key
from cleverly.exceptions import DataError
from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import case_control_known_prevalence as study
from tests.studies import case_control_known_prevalence_pilot as pilot
from tests.studies import case_control_known_prevalence_properties as properties
from tests.studies import case_control_known_prevalence_small as small
from tests.studies import mtp_study_tools as tools
from tests.studies.evidence.manifest import RECORD_CONFIGURATION_KEYS
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import replicate_seed, stream_seed

pytestmark = pytest.mark.xdist_group("case_control_known_prevalence_design")

MC = 2_000_000


def _within(value: float, target: float, se: float, k: float = 5.0) -> bool:
    return abs(value - target) <= k * se


def _population(seed: int = 7) -> pd.DataFrame:
    return law._population(np.random.default_rng(seed), MC)


def _curves(frame: pd.DataFrame, target: str) -> np.ndarray:
    """The full-data EIF of ``target`` (``rr`` on the log scale) on population rows."""
    w1, w2, a, y = (frame[c].to_numpy() for c in ("W1", "W2", "A", "Y"))
    g = law.treatment(w1, w2)
    q1, q0 = law.outcome(law.GAMMA, 1.0, w1, w2), law.outcome(law.GAMMA, 0.0, w1, w2)
    ey1, ey0 = law.TRUTH["ey1"], law.TRUTH["ey0"]
    d1 = a / g * (y - q1) + q1 - ey1
    d0 = (1.0 - a) / (1.0 - g) * (y - q0) + q0 - ey0
    return {"ey1": d1, "ey0": d0, "ate": d1 - d0, "rr": d1 / ey1 - d0 / ey0}[target]


# ----------------------------------------------------------------------------- the law


def test_the_constants() -> None:
    gamma = law.solve_gamma()
    assert gamma == pytest.approx(law.GAMMA, abs=1e-9)
    for target, value in law.truths(gamma).items():
        assert value == pytest.approx(law.TRUTH[target], abs=1e-9), target
    for m, value in law.prevalence_given_match_exact(gamma).items():
        assert value == pytest.approx(law.PREVALENCE_GIVEN_MATCH[m], abs=1e-9), m


def test_the_constants_by_monte_carlo() -> None:
    frame = _population()
    y = frame["Y"].to_numpy()
    assert _within(float(y.mean()), law.PREVALENCE, np.sqrt(0.09 / MC))
    for m, value in law.PREVALENCE_GIVEN_MATCH.items():
        level = frame["M"].to_numpy() == m
        assert _within(float(y[level].mean()), value, np.sqrt(value * (1 - value) / level.sum()))
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    q1, q0 = law.outcome(law.GAMMA, 1.0, w1, w2), law.outcome(law.GAMMA, 0.0, w1, w2)
    assert _within(float(q1.mean()), law.TRUTH["ey1"], q1.std() / np.sqrt(MC))
    assert _within(float(q0.mean()), law.TRUTH["ey0"], q0.std() / np.sqrt(MC))
    # The declared truths are rounded at 1e-10, which moves their ratio by up to about 4e-9.
    assert law.TRUTH["rr"] == pytest.approx(law.TRUTH["ey1"] / law.TRUTH["ey0"], abs=5e-9)


def test_the_set_sds_and_the_iid_ratios_by_monte_carlo() -> None:
    frame = _population(8)
    y = frame["Y"].to_numpy() == 1.0
    m = frame["M"].to_numpy()
    q0 = law.PREVALENCE
    for target in law.TARGETS:
        d = _curves(frame, target)
        for design, (kind, j) in law.DESIGNS.items():
            exact = law.set_sd(target, design)
            assert exact == pytest.approx(study.SET_SD[design, target], abs=2e-6)
            if kind == "I":
                variance = q0**2 * d[y].var() + (1 - q0) ** 2 * d[~y].var() / j
                excess = q0**2 * d[y].mean() ** 2 + (1 - q0) ** 2 * d[~y].mean() ** 2 / j
                ratio = np.sqrt((variance + excess) / variance)
                assert law.iid_row_se_ratio(target, design) == pytest.approx(
                    study.IID_SE_RATIO[design, target], abs=2e-6
                )
                assert ratio == pytest.approx(study.IID_SE_RATIO[design, target], rel=0.01)
            else:
                variance = rows = 0.0
                for level in range(3):
                    case, control = y & (m == level), ~y & (m == level)
                    case_share, control_share = case.sum() / y.sum(), control.sum() / (~y).sum()
                    q_bar = (1 - q0) * control_share / case_share
                    # Band 0 holds about 10,000 of the 2 x 10^6 rows' cases: MC error about 1%.
                    assert q_bar == pytest.approx(law.matched_control_weight(level), rel=0.05)
                    m1, m0 = d[case].mean(), d[control].mean()
                    within = q0**2 * np.mean(d[case] ** 2) + 2 * q0 * q_bar * m1 * m0
                    within += q_bar**2 * (d[control].var() / j + m0**2)
                    variance += case_share * within
                    rows += case_share * (
                        q0**2 * np.mean(d[case] ** 2) + q_bar**2 * np.mean(d[control] ** 2) / j
                    )
                witness = law.own_weights_iid_se_ratio(target)
                assert witness == pytest.approx(study.OWN_WEIGHTS_SE_RATIO[target], abs=2e-6)
                assert np.sqrt(rows / variance) == pytest.approx(witness, rel=0.01), target
            assert np.sqrt(variance) == pytest.approx(exact, rel=0.01), (design, target)


def test_the_bias_limits() -> None:
    for design in study.DESIGN_I:
        for target in law.TARGETS:
            limit = law.unweighted_limit(target, design)
            bias = law.log_scale(target, limit) - law.log_scale(target, law.TRUTH[target])
            assert bias == pytest.approx(study.UNWEIGHTED_BIAS[design, target], abs=2e-6)
    for target in law.TARGETS:
        limit = law.design_i_weights_limit(target)
        bias = law.log_scale(target, limit) - law.log_scale(target, law.TRUTH[target])
        assert bias == pytest.approx(study.DESIGN_I_WEIGHTS_BIAS[target], abs=2e-6)
        sd = law.design_i_weights_sd(target)
        assert sd == pytest.approx(study.DESIGN_I_WEIGHTS_SD[target], abs=2e-6)
    # The unweighted limit at J = 1 by reweighting the population: cases by 0.5 / q0 and
    # controls by 0.5 / (1 - q0), with the phase law's outcome probability.
    frame = _population(9)
    y, w1, w2 = (frame[c].to_numpy() for c in ("Y", "W1", "W2"))
    f1, f0 = 0.5 / law.PREVALENCE, 0.5 / (1 - law.PREVALENCE)
    weight = np.where(y == 1.0, f1, f0)
    q = law.outcome(law.GAMMA, 1.0, w1, w2)
    shifted = q * f1 / (q * f1 + (1 - q) * f0)
    value = float(np.sum(weight * shifted) / weight.sum())
    assert value == pytest.approx(law.unweighted_limit("ey1", "design_i_j1"), abs=2e-3)


# ---------------------------------------------------------------------------- the draws


def test_the_designs_draw_their_counts() -> None:
    for design, (kind, j) in law.DESIGNS.items():
        frame = law.draw(design, 300, 11)
        assert int(frame["Y"].sum()) == 300 and len(frame) == 300 * (1 + j)
        cases = frame["Y"] == 1.0
        assert frame.loc[cases, "w"].sum() == pytest.approx(law.PREVALENCE)
        assert frame.loc[~cases, "w"].sum() == pytest.approx(1 - law.PREVALENCE)
        if kind == "II":
            for _, members in frame.groupby("set"):
                assert len(members) == 1 + j and members["Y"].sum() == 1.0
                assert members["M"].nunique() == 1


def test_matched_controls_follow_the_case_bands() -> None:
    frame = law.draw("design_ii_j2", 20_000, 12)
    cases = frame[frame["Y"] == 1.0]
    p_m = {
        m: law.PREVALENCE_GIVEN_MATCH[m] * float(norm.cdf(hi) - norm.cdf(lo)) / law.PREVALENCE
        for m, (lo, hi) in enumerate(zip((-np.inf, *law.CUTS), (*law.CUTS, np.inf), strict=True))
    }
    assert sum(p_m.values()) == pytest.approx(1.0, abs=1e-9)
    for m, share in p_m.items():
        observed = float((cases["M"] == m).mean())
        assert _within(observed, share, np.sqrt(share * (1 - share) / len(cases)))


# ---------------------------------------------------------------------------- the fits


def test_the_fits_are_the_declared_ones() -> None:
    primary = law.arguments("case_control", "design_i_j1")["case_control"]
    assert primary.prevalence == law.PREVALENCE and primary.prevalence_se == 0.0
    matched = law.arguments("case_control", "design_ii_j2")["case_control"]
    assert matched.matched_set == "set" and matched.matched_on == "M"
    assert dict(matched.prevalence_given_match) == law.PREVALENCE_GIVEN_MATCH
    assert law.arguments("iid_rows", "design_i_j3")["weights"] == "w"
    assert law.arguments("design_i_weights", "design_ii_j2")["weights"] == "w"
    assert law.arguments("own_weights_iid", "design_ii_j2")["weights"] == "w_own"
    assert "weights" not in law.arguments("unweighted", "design_i_j1")
    assert law.estimator(3).estimands == law.TARGETS


def test_the_iid_arms_reproduce_the_primary_estimate() -> None:
    for design, arm in (("design_i_j1", "iid_rows"), ("design_ii_j2", "own_weights_iid")):
        frame = law.draw(design, 300, 13)
        primary = law.fit("case_control", design, frame, 3)
        fixed = law.fit(arm, design, frame, 3)
        for target in law.TARGETS:
            assert float(fixed.estimates[target].psi) == pytest.approx(
                float(primary.estimates[target].psi), rel=1e-6
            ), (design, target)


def test_the_own_weights_are_the_library_weights() -> None:
    """``w_own`` is proportional to the library's design-II weights, set by set."""
    frame = law.draw("design_ii_j2", 300, 15)
    case = frame["Y"] == 1.0
    q = frame["M"].map(law.PREVALENCE_GIVEN_MATCH)
    library = np.where(case, 1.0, (1.0 - q) / (q * 2))
    ratio = frame["w_own"].to_numpy() / library
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
    for m in range(3):
        weight = (
            law.PREVALENCE * (1 - law.PREVALENCE_GIVEN_MATCH[m]) / law.PREVALENCE_GIVEN_MATCH[m]
        )
        assert weight == pytest.approx(law.matched_control_weight(m), rel=1e-8)


@pytest.mark.usefixtures("without_sparse_arm_label")  # 300 cases: arms under the X151-F5 floor
def test_an_estimated_prevalence_reads_experimental_and_a_declared_one_supported() -> None:
    """No cell measured ``prevalence_se > 0``, so the key keeps such a fit off the rows."""
    frame = law.draw("design_i_j1", 300, 14)
    roles = law.arguments("case_control", "design_i_j1")
    declared = law.fit("case_control", "design_i_j1", frame, 7)
    estimated = (
        law.estimator(7)
        .fit(
            frame,
            **{**roles, "case_control": CaseControl(prevalence=law.PREVALENCE, prevalence_se=0.01)},
        )
        .single()
    )
    keys = {
        name: point_key(result.estimator, result.data, tuple(result.estimates))
        for name, result in (("declared", declared), ("estimated", estimated))
    }
    assert dict(keys["declared"][0].options)["prevalence"] == "declared"
    assert dict(keys["estimated"][0].options)["prevalence"] == "estimated"
    rows = study.support_rows()
    assert rows[0].matches(*keys["declared"])
    assert not any(row.matches(*keys["estimated"]) for row in rows)
    assert all(e.support.label == "supported" for e in declared.estimates.values())
    assert all(e.support.label == "experimental" for e in estimated.estimates.values())


MEASURED = frozenset({"ey1", "ey0", "ate", "rr"})
OR_REASON = (
    "The case-control study measured intervals for the arm means, ATE and risk ratio only. "
    "It did not measure the odds ratio interval."
)


def _reported(frame: pd.DataFrame, design: str, *targets: str, **options: Any) -> Any:
    estimator = law.estimator(7)
    estimator.estimands = targets
    roles = {**law.arguments("case_control", design), **options}
    return estimator.fit(frame, **roles).single()


def _check_or(record: Any, row: Any) -> None:
    assert record.label == "experimental"
    assert OR_REASON in record.reason
    assert record.row == row.id
    assert record.limits == row.limits
    assert study.SLUG not in record.evidence


@pytest.mark.parametrize("design", study.DESIGN_I)
def test_design_i_support_by_reported_target(design: str) -> None:
    from cleverly._support import classify_key
    from cleverly.estimators.serialize import dumps, loads

    frame = law.draw(design, 2000, 14)
    mixed = _reported(frame, design, *law.TARGETS, "or")
    row = classify_key(*point_key(mixed.estimator, mixed.data, tuple(mixed.estimates))).row
    assert row is not None and row.id == "T-case-control.design-i"
    assert any(
        "Accepted limit (X315-calibrated-variance)" in limit
        and "conservative" in limit
        and "mean under no treatment and the risk ratio" in limit
        for limit in row.limits
    )
    restored = loads(dumps(mixed))
    for name, estimate in mixed.estimates.items():
        record = estimate.support
        assert restored.estimates[name].support == record
        if name in MEASURED:
            assert record.label == "supported"
            assert record.row == row.id and record.limits == row.limits
            assert record.evidence == row.evidence
            assert row.id in record.reason
    for name in ("rr", "or"):
        direct = _reported(frame, design, name).estimates[name]
        joint = mixed.estimates[name]
        assert direct.support == joint.support
        numbers = (direct.psi, direct.std_error, *direct.ci)
        assert np.isfinite(numbers).all()
        assert numbers == pytest.approx((joint.psi, joint.std_error, *joint.ci))
    _check_or(mixed.estimates["or"].support, row)
    summary = mixed.summary(detail="full")
    assert "experimental" not in summary.note_codes
    expected = {**dict.fromkeys(MEASURED, "supported"), "or": "experimental"}
    rows = summary.table("estimates").rows
    assert {
        cells[0].value: mixed.estimates[cells[0].value].support.label for cells in rows
    } == expected
    table = mixed.to_frame().set_index("estimand")
    assert "support" not in table and set(table.index) == set(expected)
    assert OR_REASON in mixed.estimates["or"].support.reason


def test_a_wide_outcome_model_is_named_beside_the_unmeasured_target() -> None:
    """X237 and X240 both label this fit, and neither reason hides the other."""
    design = study.DESIGN_I[0]
    frame = law.draw(design, 2000, 14).reset_index(drop=True)
    noise = np.random.default_rng(1).normal(size=(len(frame), 150))
    names = [f"x{i}" for i in range(noise.shape[1])]
    frame = pd.concat([frame, pd.DataFrame(noise, columns=names)], axis=1)
    estimator = law.estimator(7)
    estimator.estimands = ("ey1", "ey0", "rr", "or")
    estimator.outcome_learner = LogisticRegression(max_iter=300)
    estimator.treatment_learner = LogisticRegression(max_iter=300)
    roles = law.arguments("case_control", design)
    roles["covariates"] = [*roles["covariates"], *names]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(frame, **roles).single()
    for name in ("ey1", "ey0", "rr", "or"):
        support = fit[name].support
        assert support.label == "experimental"
        assert _WIDE_OPENING in support.reason
        assert (OR_REASON in support.reason) == (name == "or")
    assert fit.ratio("ey1", "ey0").support.label == "experimental"


@pytest.mark.parametrize("design", study.DESIGN_I)
def test_case_control_derived_target_ignores_display_name(design: str) -> None:
    from cleverly._support import classify_key

    frame = law.draw(design, 2000, 14)
    fit = _reported(frame, design, "ey1", "ey0")
    row = classify_key(*point_key(fit.estimator, fit.data, tuple(fit.estimates))).row
    assert row is not None
    forward = fit.ratio("ey1", "ey0", name="or")
    reverse = fit.ratio("ey0", "ey1", name="rr")
    for ratio in (forward, reverse):
        assert ratio.support.label == "supported"
        assert ratio.support.row == row.id and ratio.support.limits == row.limits
        assert ratio.support.evidence == (study.SLUG,)
    assert reverse.psi == pytest.approx(1 / forward.psi)
    assert reverse.variance == pytest.approx(forward.variance)
    np.testing.assert_allclose(reverse.influence_curve, -forward.influence_curve)
    assert reverse.ci == pytest.approx(tuple(1 / x for x in forward.ci[::-1]))
    for alias in (None, "rr"):
        odds = fit.ratio("ey1", "ey0", kind="or", name=alias)
        _check_or(odds.support, row)
    _check_or(fit.ratio("ey0", "ey1", kind="or", name="rr").support, row)
    product = fit.contrast(lambda p: float(p[0] * p[1]), ("ey1", "ey0"), name="rr")
    assert product.support.label == "experimental"
    assert product.support.row is None and not product.support.evidence
    assert product.support.limits == row.limits
    assert "A custom function cannot establish a match" in product.support.reason
    assert "It did not measure this contrast." in product.support.reason
    assert f"Input rows are {row.id}." in product.support.reason


def test_matched_target_gate_independent_of_sparse_arms() -> None:
    from cleverly._support import (
        BINARY_ASSUMPTION,
        CLUSTER_POPULATION,
        classify_key,
        combine_support,
        support_for,
    )
    from cleverly.estimators.base import fit_effective_clusters

    design = "design_ii_j2"
    fit = _reported(law.draw(design, 2000, 14), design, "rr", "or")
    classification = classify_key(*point_key(fit.estimator, fit.data, tuple(fit.estimates)))
    effective = fit_effective_clusters(fit.data)
    assert effective.count == 2000 and effective.rounded >= 40
    assert classification.key.dependence == "clustered"
    row = classification.row
    assert row is not None and row.id == "T-case-control.design-ii"
    # The rerun cleared the matched limitation. The new warning belongs to Design I.
    for limit in row.limits:
        assert "X151-F5" not in limit
        assert "X315-calibrated-variance" not in limit
    # Classify the arm means on this same matched design before deriving the two ratios.
    names = ("ey1", "ey0")
    arms = classify_key(*point_key(fit.estimator, fit.data, names))
    assert arms.row == row
    parents = [support_for(arms, "influence_curve", estimand=name) for name in names]
    assert all(parent.label == "supported" for parent in parents)
    odds = combine_support(parents, kind="derived", interval="wald", arm_ratio="or")
    _check_or(odds, row)
    assert odds.reason.count(OR_REASON) == 1
    ratio = combine_support(
        parents, kind="derived", interval="wald", quantity="risk ratio", arm_ratio="rr"
    )
    assert ratio == parents[0]
    for record in (odds, ratio):
        assert record.reason.count(CLUSTER_POPULATION) == 1
        assert record.reason.count(BINARY_ASSUMPTION) == 1
    for status in ("influence_curve", "no_cluster_variance_plugin"):
        risk = support_for(classification, status, estimand="rr")
        assert risk.label == "supported" and risk.evidence == row.evidence
        assert risk.row == row.id and risk.limits == row.limits
        _check_or(support_for(classification, status, estimand="or"), row)
        for unknown in (None, "unmeasured"):
            assert support_for(classification, status, estimand=unknown).label == "experimental"
    for estimate in fit.estimates.values():
        assert estimate.support.row == row.id and estimate.support.limits == row.limits
        sparse = estimate.leverage.label_count < 160
        assert estimate.inference == ("sparse_arm_plugin" if sparse else "influence_curve")
        if estimate.name == "rr":
            assert estimate.support.label == ("experimental" if sparse else "supported")
        else:
            _check_or(estimate.support, row)


def test_matched_ratios_below_the_cluster_floor() -> None:
    from cleverly._support import CLUSTER_COUNT, classify_key
    from cleverly.estimators.base import fit_effective_clusters

    design = "design_ii_j2"
    fit = _reported(law.draw(design, 300, 14), design, "rr", "or")
    classification = classify_key(*point_key(fit.estimator, fit.data, tuple(fit.estimates)))
    assert dict(classification.key.options)[CLUSTER_COUNT] == 300
    assert fit_effective_clusters(fit.data).rounded < 40
    assert classification.key.dependence == "t"
    assert classification.row is None
    for estimate in fit.estimates.values():
        assert estimate.support.row is None and estimate.support.label == "experimental"


def test_ratios_with_estimated_prevalence_and_without_case_control() -> None:
    design = "design_i_j1"
    frame = law.draw(design, 2000, 14)
    declaration = CaseControl(prevalence=law.PREVALENCE, prevalence_se=0.01)
    estimated = _reported(frame, design, "rr", "or", case_control=declaration)
    ordinary = _reported(frame, design, "ey1", "ey0", "rr", "or", case_control=None)
    for name in ("rr", "or"):
        record = estimated.estimates[name].support
        assert record.label == "experimental" and record.row is None
        assert "No registered study" in record.reason
        assert ordinary.estimates[name].support.label == "supported"
        assert ordinary.ratio("ey1", "ey0", kind=name).support.label == "supported"


def test_sparse_arm_restamp_keeps_both_reasons() -> None:
    from cleverly._inference_status import STATUS_RECORDS
    from cleverly._support import classify_key

    design = "design_i_j1"
    fit = _reported(law.draw(design, 100, 14), design, "rr", "or")
    row = classify_key(*point_key(fit.estimator, fit.data, tuple(fit.estimates))).row
    assert row is not None
    sparse = STATUS_RECORDS["sparse_arm_plugin"]
    assert sparse.shown_reason is not None and sparse.reopened_by is not None
    for estimate in fit.estimates.values():
        assert estimate.inference == "sparse_arm_plugin"
        assert estimate.support.label == "experimental"
        assert sparse.shown_reason in estimate.support.reason
        assert sparse.reopened_by in estimate.support.evidence
    _check_or(fit.estimates["or"].support, row)
    assert OR_REASON not in fit.estimates["rr"].support.reason


def test_labelled_arms_keep_their_target_through_derived_bootstrap() -> None:
    from cleverly._support import BINARY_ASSUMPTION, classify
    from cleverly.inference.bootstrap import BootstrapResult
    from cleverly.inference.results import attach_bootstrap

    design = "design_i_j1"
    frame = law.draw(design, 2000, 14)
    frame["A"] = frame["A"].map({0.0: "control", 1.0: "treated"})
    fit = _reported(frame, design, "ey")
    top, bottom = "ey[treated]", "ey[control]"
    assert set(fit.estimates) == {top, bottom}
    assert all(e.support.label == "supported" for e in fit.estimates.values())
    # fit_case_control classifies the resolved "ey" request before expanding its arm labels.
    classification = classify(
        fit.estimator, fit.data, fit.config.estimands, conditions=fit.config.support_conditions
    )
    row = classification.row
    assert row is not None and row.id == "T-case-control.design-i"
    assert fit.ratio(top, bottom).support.label == "supported"
    _check_or(fit.ratio(top, bottom, kind="or", name="rr").support, row)
    # The design refuses bootstrap fitting. Attach synthetic draws only to exercise
    # the separate record built when a derived result already has parent summaries.
    draws = BootstrapResult(
        draws={top: np.linspace(0.11, 0.16, 200), bottom: np.linspace(0.07, 0.04, 200)},
        n_requested=200,
        n_failed=0,
        resampling="iid",
    )
    fitted = attach_bootstrap(fit, draws, classification=classification)
    odds = fitted.ratio(top, bottom, kind="or", name="rr")
    assert OR_REASON in odds.bootstrap.support.reason
    risk = fitted.ratio(top, bottom)
    assert risk.support.label == "supported"
    for derived in (odds, risk):
        record = derived.bootstrap.support
        assert record.label == "experimental"
        assert record.row is None and not record.evidence
        assert record.limits == row.limits
        assert "bootstrap interval construction" in record.reason
        assert f"Input rows are {row.id}." in record.reason
    assert OR_REASON not in risk.bootstrap.support.reason
    # The combined reason keeps one binary qualification after all target restrictions.
    prohibition = f"Row {row.id} licenses no bootstrap interval for this estimate."
    for name, estimate in fitted.estimates.items():
        parent = estimate.bootstrap.support
        assert parent.label == "experimental"
        assert parent.reason == f"{prohibition} {BINARY_ASSUMPTION}"
        counts = f"{name} has 200 usable refits out of 200 requested at 95% confidence."
        for derived in (odds, risk):
            reason = derived.bootstrap.support.reason
            assert f"{counts} {prohibition}" in reason
            assert reason.count(BINARY_ASSUMPTION) == 1


def test_the_registered_rows_are_the_declared_rows() -> None:
    """``cleverly._support_rows`` holds the rows the study declared before its run, unchanged.

    A clustered row also holds the cluster imbalance and the fewest clusters its cells drew
    (X182-F13, ``CLUSTER_LIMITS``; X182-F14, ``CLUSTER_COUNTS``), which the declaration
    predates; each is compared on its own.
    """
    from dataclasses import replace

    from cleverly._support import CLUSTER_COUNT, CLUSTER_SIZE
    from cleverly._support_rows import CLUSTER_COUNTS, CLUSTER_LIMITS, POINT_ROWS

    held = {row.id: row for row in POINT_ROWS if study.SLUG in row.evidence}
    declared = {row.id: row for row in study.support_rows()}
    assert set(held) == set(declared)
    for row_id, row in declared.items():
        assert held[row_id].wald_estimands == MEASURED
        designs = study.DESIGN_I if row_id.endswith("design-i") else study.DESIGN_II
        for design in designs:
            assert set(study.SCENARIOS[design]) == {study.label(t) for t in MEASURED}
            assert {c for c in study.CALIBRATION_LABELS if design in c} == {
                study.cell_label(study.PRIMARY_ARM, design, t) for t in MEASURED
            }
        options = dict(held[row_id].key.options)
        assert options.pop(CLUSTER_SIZE, None) == CLUSTER_LIMITS.get(row_id), row_id
        assert options.pop(CLUSTER_COUNT, None) == CLUSTER_COUNTS.get(row_id), row_id
        key = replace(held[row_id].key, options=tuple(sorted(options.items())))
        assert (
            key,
            held[row_id].kinds,
            held[row_id].evidence,
            held[row_id].cells,
            held[row_id].stacked_score_learners,
        ) == (row.key, row.kinds, row.evidence, row.cells, row.stacked_score_learners), row_id
        assert set(row.limits) <= set(held[row_id].limits), row_id


def test_the_support_rows_match_the_primary_arms_alone() -> None:
    # The registered rows: the declared ones with design II's cluster imbalance (X182-F13)
    # and its fewest clusters (X182-F14).
    from cleverly._support_rows import POINT_ROWS

    held = {row.id: row for row in POINT_ROWS}
    rows = dict(zip(("I", "II"), (held[row.id] for row in study.support_rows()), strict=True))
    for design, (kind, _) in law.DESIGNS.items():
        # 2,000 cases, as the cells drew: design II's row covers only fits with at least the
        # 2,000 matched sets its cells drew (X182-F14). (At 300 the matched sets also weigh to
        # fewer than 40 effective clusters, X151-F1, which keys the fit on the t tier.)
        frame = law.draw(design, 2000, 14)
        for arm in law.ARMS[kind]:
            result = law.fit(arm, design, frame, 7)
            key = point_key(result.estimator, result.data, tuple(result.estimates))
            assert rows[kind].matches(*key) == (arm == study.PRIMARY_ARM), (design, arm)
            other = rows["II" if kind == "I" else "I"]
            assert not other.matches(*key), (design, arm)


# ---------------------------------------------------------------------------- the cells


def test_the_cells() -> None:
    assert set(study.SCENARIOS) == set(law.DESIGNS)
    assert len(study.CALIBRATION_LABELS) == 12
    calibration = study.PROPERTY_CELLS[study.CALIBRATION]
    bias = study.PROPERTY_CELLS[study.BIAS]
    gated_ii = sum(study.DESIGN_II_BIAS_GATED.values())
    assert len(calibration) == 12 * 3 + 8 + 4 + (4 - gated_ii)
    assert len(bias) == 8 + gated_ii
    every = [cell for design in law.DESIGNS for cell in properties._design_cells(design)]
    declared = [f"{p}/{c}" for p, cells in study.PROPERTY_CELLS.items() for c in cells]
    assert sorted(every) == sorted(declared)
    assert study.STUDY.publication_policy == "reporting"  # Accepted X315 limit in design I
    assert study.STUDY.bias_row_families == frozenset({study.BIAS})


def test_the_iid_control_is_gated_only_where_its_ratio_leaves_the_band() -> None:
    gated = {key for key, value in study.IID_GATED.items() if value}
    assert gated == {(d, t) for d in study.DESIGN_I for t in ("ey1", "ey0")}
    # The design-I ate ratio sits inside the band, at its edge: a reported diagnostic.
    assert 1.05 < study.IID_SE_RATIO["design_i_j3", "ate"] < study.IID_GATE
    # The design-II witness clears the band on ey1 alone, but is reported on every target
    # (design review 2): gated at 3,600 it would have power 0.92, 0.0017 above the 0.90 line.
    assert {t for t, r in study.OWN_WEIGHTS_SE_RATIO.items() if r > study.IID_GATE} == {"ey1"}
    assert not any(study.OWN_WEIGHTS_GATED.values())
    assert all(study.own_weights_cell(t).endswith("__reported") for t in law.TARGETS)


# --------------------------------------------------------------------------- the sizes


def test_the_calibration_count_at_target() -> None:
    assert tools.at_target(tools.C_FIT, 12) == 3_600 == properties.CALIBRATION_REPLICATES
    assert tools.per_arm_replicates([1.0] * 12, pilot.PILOT_DRAWS)["R"] is None


def test_the_controls_have_power() -> None:
    low, high = study.STUDY.margins.calibration_se_ratio
    sigma = tools.C_FIT / np.sqrt(2.0 * properties.CALIBRATION_REPLICATES)
    inflated = [study.IID_SE_RATIO[key] for key, gated in study.IID_GATED.items() if gated]
    # Every gated inflated-SE control has at least the power a gated control needs (0.90, the
    # floor of the design-II bias rule). The weakest is design I's ey0 at J = 1 (1.135, 0.98).
    powers = {}
    for ratio in inflated:
        spread = ratio * sigma
        powers[ratio] = float(norm.cdf((ratio - high - tools.Z * spread) / spread))
    assert min(powers.values()) >= properties.DESIGN_II_POWER_FLOOR, powers
    ey0 = [powers[study.IID_SE_RATIO[d, "ey0"]] for d in study.DESIGN_I]
    assert ey0 == pytest.approx([0.976, 0.995], abs=0.002)
    # The declared reading's chance of a false red or a non-failing control: about 6%.
    family = float(
        tools.cell_pass(np.array([1.0]), properties.CALIBRATION_REPLICATES, tools.C_FIT)[0]
    )
    assert 1.0 - family**12 * ey0[0] * ey0[1] == pytest.approx(0.06, abs=0.005)
    # The noise control at one set SD: the cell's own SD, so the noisy ratio is 1 / sqrt(2).
    assert float(norm.cdf((low - tools.Z * sigma - 1 / np.sqrt(2)) / sigma)) >= 0.99
    # The unweighted bias at the primary's SD, even at 400 draws.
    for (design, target), bias in study.UNWEIGHTED_BIAS.items():
        sd = study.SET_SD[design, target] / np.sqrt(law.N1)
        assert tools.necessity_power(abs(bias) / sd, tools.R_STEP) >= 0.99, (design, target)


def test_the_design_ii_rule() -> None:
    """Every design-II target is a gated control at its exact bias over the arm's exact SD."""
    for target in law.TARGETS:
        sd = study.DESIGN_I_WEIGHTS_SD[target] / np.sqrt(law.N1)
        size = abs(study.DESIGN_I_WEIGHTS_BIAS[target]) / sd
        assert size > 1.4, target
        assert properties.design_ii_bias_gated(
            study.DESIGN_I_WEIGHTS_BIAS[target], sd, properties.CALIBRATION_REPLICATES
        ), target
        assert study.DESIGN_II_BIAS_GATED[target]
    # Deliberate mutation: the earlier law (0.8, 0.7, 0.6) left ey1 at 0.27 of the arm's SD,
    # which no declared count powers; the rule refuses it.
    old = (0.000674, 0.110430 / np.sqrt(law.N1))
    assert not properties.design_ii_bias_gated(*old, properties.CALIBRATION_REPLICATES_CEILING)
    # The measured floor, read on the 2,000-draw pilot: 0.31 (power 0.90 at 3,600) plus six
    # MC SEs of a standardized bias there.
    needed = 0.25 + (tools.Z + norm.ppf(0.90)) / np.sqrt(properties.CALIBRATION_REPLICATES)
    assert needed == pytest.approx(0.31, abs=0.005)
    assert (
        pytest.approx(needed + 6.0 / np.sqrt(tools.EXTENDED_PILOT_DRAWS), abs=0.01)
        == properties.DESIGN_II_MEASURED_FLOOR
    )


def test_a_pilot_records_a_failed_arm_and_goes_on(monkeypatch: Any) -> None:
    fit = law.fit

    def failing(arm: str, design: str, frame: pd.DataFrame, seed: int) -> Any:
        if arm == "own_weights_iid":
            raise DataError("a malformed matched set")
        return fit(arm, design, frame, seed)

    monkeypatch.setattr(law, "N1", 300)
    monkeypatch.setattr(law, "fit", failing)
    record = pilot.one(("design_ii_j2", 0))
    failed = [record["readings"][f"own_weights_iid:{t}"] for t in law.TARGETS]
    assert all(x["failed"] and x["error"] == "DataError" for x in failed)
    kept = [v for k, v in record["readings"].items() if not k.startswith("own_weights_iid")]
    assert len(kept) == 8 and not any(x["failed"] for x in kept)
    assert set(pilot.THREAD_VARIABLES) >= {"VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"}


# --------------------------------------------------------------------------- the pilot


def _pilot() -> pd.DataFrame:
    if not pilot.PILOT_CSV.exists():
        pytest.skip("the sizing pilot has not been run")
    return pd.read_csv(pilot.PILOT_CSV).set_index("cell")


def test_a_resumed_pilot_skips_a_cut_line(tmp_path: Any) -> None:
    path = tmp_path / "pilot_design_i_j1_0_9.jsonl"
    path.write_text(json.dumps({"design": "design_i_j1", "replicate": 0}) + '\n{"design": "desi')
    assert set(pilot.read_raw(tmp_path)) == {("design_i_j1", 0)}


def test_the_pilot_covers_every_cell() -> None:
    frame = _pilot()
    assert (frame["draws"] + frame["failures"] == tools.EXTENDED_PILOT_DRAWS).all()
    rates = frame["failure_rate"]
    assert (rates < study.FAILURE_BOUND).all(), rates[rates >= study.FAILURE_BOUND].to_dict()


def test_the_calibration_count_meets_the_pilot_rule() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    sized = properties.calibration_count(frame["se_ratio"].to_dict(), frame["implied_c"].to_dict())
    assert sized["declared"] == properties.CALIBRATION_REPLICATES, sized


def test_no_pilot_cell_is_a_confirmed_departure() -> None:
    confirmed = tools.confirmed_departures(_pilot().loc[list(study.CALIBRATION_LABELS)])
    assert confirmed == {"se_ratio": [], "coverage": []}, f"diagnose {confirmed} first"


def test_the_design_ii_controls_meet_the_pilot_rule() -> None:
    frame = _pilot()
    for target in law.TARGETS:
        row = frame.loc[study.cell_label("design_i_weights", study.DESIGN_II[0], target)]
        gated = properties.design_ii_bias_gated(
            study.DESIGN_I_WEIGHTS_BIAS[target],
            float(row["estimate_sd"]),
            properties.CALIBRATION_REPLICATES,
        )
        assert study.DESIGN_II_BIAS_GATED[target] == gated, target
        measured = abs(float(row["standardized_bias"]))
        assert measured >= properties.DESIGN_II_MEASURED_FLOOR, (target, measured)


def test_the_unweighted_controls_have_power_at_the_pilot_spread() -> None:
    frame = _pilot()
    for (design, target), bias in study.UNWEIGHTED_BIAS.items():
        sd = float(frame.loc[study.cell_label("unweighted", design, target), "estimate_sd"])
        power = tools.necessity_power(abs(bias) / sd, properties.CALIBRATION_REPLICATES)
        assert power >= 0.99, (design, target, power)


def test_no_pilot_bias_leg_is_a_confirmed_shortfall() -> None:
    frame = _pilot().loc[list(study.CALIBRATION_LABELS)]
    read = tools.bias_departures(frame, study.PRIMARY_REPLICATES)
    assert not read["confirmed"], f"diagnose {read['confirmed']} first ({read})"


# --------------------------------------------------------------------------- the seeds


def _others() -> list[Any]:
    mine = {study.STUDY.slug, small.STUDY.slug}
    return [record for record in registered() if record.slug not in mine]


def test_the_record_seeds_are_unused() -> None:
    from tests.studies import two_phase_tmle, two_phase_tmle_pilot, two_phase_tmle_small

    others = {record.seed for record in _others()} | {
        record.resampling_seed for record in _others() if record.resampling_seed is not None
    }
    others |= {
        two_phase_tmle.SEED,
        two_phase_tmle.RESAMPLING_SEED,
        two_phase_tmle_small.SEED,
        two_phase_tmle_small.RESAMPLING_SEED,
        two_phase_tmle_pilot.PILOT_SEED,
        two_phase_tmle_pilot.PILOT_SEED + 1,
    }
    declared = {
        study.SEED,
        study.RESAMPLING_SEED,
        small.SEED,
        small.RESAMPLING_SEED,
        pilot.PILOT_SEED,
        pilot.PILOT_SEED + 1,
    }
    assert len(declared) == 6
    assert not declared & others


def test_no_drawn_seed_repeats() -> None:
    ceiling = properties.CALIBRATION_REPLICATES_CEILING
    designs = tuple(law.DESIGNS)
    samples = (
        {
            replicate_seed(r, d, i)
            for r in (study.STUDY, small.STUDY)
            for d in designs
            for i in range(1_200)
        },
        {
            stream_seed(study.STUDY, "property_sample", study.CALIBRATION, d, i)
            for d in designs
            for i in range(ceiling)
        },
        {pilot.sample_seed(d, i) for d in designs for i in range(tools.EXTENDED_PILOT_DRAWS)},
    )
    fits = (
        {
            stream_seed(r, "fit_seed", "primary", d, i)
            for r in (study.STUDY, small.STUDY)
            for d in designs
            for i in range(1_200)
        },
        {
            stream_seed(study.STUDY, "fit_seed", study.CALIBRATION, d, i)
            for d in designs
            for i in range(ceiling)
        },
        {pilot.fit_seed(d, i) for d in designs for i in range(tools.EXTENDED_PILOT_DRAWS)},
    )
    for group in (samples, fits):
        assert sum(len(s) for s in group) == len(set().union(*group))


def test_the_named_streams_are_distinct_from_every_registered_study() -> None:
    labels = [("interval_calibration", "x"), ("efficiency_noise", "x")]
    records = [*_others(), study.STUDY, small.STUDY]
    seeds = [stream_seed(record, *label) for record in records for label in labels]
    assert len(set(seeds)) == len(seeds)


def test_the_small_record_is_reporting_only() -> None:
    assert small.STUDY.n == law.N1_SMALL and small.STUDY.publication_policy == "reporting"
    assert not small.STUDY.property_cells and small.STUDY.scenarios == study.STUDY.scenarios


def test_no_configuration_key_is_one_the_record_owns() -> None:
    """The manifest refuses a configuration key the record owns (the smoke found ``n``)."""
    for module in (study, small):
        assert not RECORD_CONFIGURATION_KEYS & set(module.CONFIGURATION), module.SLUG
