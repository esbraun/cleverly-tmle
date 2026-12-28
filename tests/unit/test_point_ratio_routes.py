"""Compare post-fit arm ratios with the corresponding registered fit on identical data."""

from __future__ import annotations

from copy import copy
from typing import Any

import pytest

from cleverly._inference_status import (
    ARM_COUNT_UNAVAILABLE_REASON,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
)
from cleverly._support import combine_support
from tests.unit.test_point_contrast_support import PAIR, STUDIES, TARGETS, _same_ratio, _supported


def _compare(means: Any, full: Any, row: str, pair: tuple[str, str] = PAIR) -> None:
    for name in pair:
        assert means[name].support.row == row
        assert means[name].support.label == "supported"
    for kind in ("rr", "or"):
        native = full.ratio(*pair, kind=kind)
        assert native.name not in means.estimates
        post = means.ratio(*pair, kind=kind, name="renamed")
        if kind == "or" and row.startswith("T-case-control"):
            assert native.support.label == post.support.label == "experimental"
            continue
        registered = full[native.name]
        _same_ratio(post, registered)
        _same_ratio(native, registered)
        for result in (post, native):
            _supported(result, row, STUDIES[row])


def _restricted(means: Any, full: Any, row: str) -> None:
    """A matching interval still needs both inputs to clear their arm checks."""
    direct = row == "RZ01"
    reason = (
        ARM_COUNT_UNAVAILABLE_REASON if direct else STATUS_RECORDS[SPARSE_ARM_STATUS].shown_reason
    )
    assert reason
    for fit in (means, full):
        for name in PAIR:
            arm = fit[name]
            assert arm.support.row == row
            if direct or name == "ey1":
                assert arm.support.label == "experimental"
                assert reason in arm.support.reason
                if direct:
                    assert arm.leverage is None
            else:
                assert arm.support.label == "supported"
        for kind in ("rr", "or"):
            result = fit.ratio(*PAIR, kind=kind)
            assert result.support.label == "experimental"
            assert reason in result.support.reason
            assert result.support == combine_support(
                [fit[k].support for k in PAIR], kind="derived", interval="wald", arm_ratio=kind
            )
            if row.startswith("T-case-control"):
                missing = "It did not measure the odds ratio interval."
                assert (missing in result.support.reason) == (kind == "or")
            if kind == "rr" or direct:
                _same_ratio(result, full[kind])
    assert full["rr"].support.label == "experimental"
    assert reason in full["rr"].support.reason


def _compare_refit(full: Any, row: str) -> None:
    estimator = copy(full.estimator)
    estimator.estimands = ("ey",) if full.data.n_arms == 3 else PAIR
    means = estimator.fit(full.data)[full.intermediate_value]
    if full.data.n_arms == 2:
        _compare(means, full, row)
        return
    reference = full.config.reference_arm
    for code in full.data.arm_codes:
        if code != reference:
            pair = (f"ey[{full.data.arm_label(code)}]", f"ey[{full.data.arm_label(reference)}]")
            _compare(means, full, row, pair)


@pytest.mark.parametrize("arm,row", [("A-both", "T02.binary"), ("D-both", "RZ01")])
def test_riesz_analytic_twin_and_direct_representer(arm: str, row: str) -> None:
    from tests.studies import riesz_point as study
    from tests.studies.riesz_study_tools import fit_arm

    frame, _ = study.draw_from_seed(study.SCENARIO, 4000, 47610)
    means = fit_arm(study.ARMS[arm], frame, 0, estimands=PAIR)
    full = fit_arm(study.ARMS[arm], frame, 0, estimands=TARGETS)
    for fit in (means, full):
        key = fit.config.support_key
        assert key.engine == ("riesz_tmle",)
        assert dict(key.options)["representer"] == ("analytic" if arm == "A-both" else "direct")
    if row == "RZ01":
        _restricted(means, full, row)
    else:
        _compare(means, full, row)


@pytest.mark.parametrize(
    "row",
    ["T06", "T08", "T26.binary", "T26.three_arm", "T30", "T31"],
)
def test_point_designs(row: str) -> None:
    from sklearn.linear_model import LogisticRegression

    from cleverly.estimators import TMLE
    from tests.studies.support_cases import _roles, frame

    multi = row in {"T08", "T26.three_arm"}
    mar = row.startswith("T26") or row == "T30"
    sample = frame(
        n=1800,
        seed=47610,
        arms=3 if multi else 2,
        weights=row == "T06",
        intermediate=row == "T30",
        delta=mar,
        known=row == "T31",
    )
    estimator = TMLE(
        cross_fit=row.startswith("T26"),
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=None if row == "T31" else LogisticRegression(max_iter=1000),
        missingness_learner=LogisticRegression(max_iter=1000) if mar else None,
        intermediate_learner=LogisticRegression(max_iter=1000) if row == "T30" else None,
        estimands=("ey", "rr", "or") if multi else TARGETS,
        reference=0.0 if multi else None,
        simultaneous=False,
        random_state=47610,
    )
    results = estimator.fit(
        sample, outcome="Y", treatment="A", covariates=["W1", "W2"], **_roles(sample)
    )
    assert len(results) == (2 if row == "T30" else 1)
    for full in results.values():
        _compare_refit(full, row)


@pytest.mark.parametrize("design", ["design_i_j1", "design_i_j3", "design_ii_j2"])
def test_declared_prevalence(design: str) -> None:
    from tests.studies import _case_control_known_prevalence_law as law

    # The matched design starts at 2,000 sets, irrespective of the number of rows.
    sample = law.draw(design, 2000 if design == "design_ii_j2" else 700, 47610)
    fitted = law.fit("case_control", design, sample, 0)
    if design == "design_ii_j2":
        estimator = copy(fitted.estimator)
        estimator.estimands = PAIR
        means = estimator.fit(fitted.data).single()
        _restricted(means, fitted, "T-case-control.design-ii")
    else:
        _compare_refit(fitted, "T-case-control.design-i")


def test_matched_case_control_above_the_arm_floor() -> None:
    from tests.studies import _case_control_known_prevalence_law as law

    # The matched design weights can sharply reduce the effective arm size.
    # Keep the same law and seed but supply more independent matched sets.
    sample = law.draw("design_ii_j2", 8000, 47610)
    full = law.fit("case_control", "design_ii_j2", sample, 0)
    _compare_refit(full, "T-case-control.design-ii")


@pytest.mark.parametrize(
    "row", ["D02", "D12", "D09", "D10.outcome", "D10.outcome_treatment", "D10.three_arm"]
)
def test_guarded_multiarm_and_missingness(row: str) -> None:
    from tests.studies import canonical_composite_drtmle as composite
    from tests.studies import canonical_multi_arm_drtmle as multi
    from tests.studies import canonical_multi_arm_mar_drtmle as randomized

    if row in {"D02", "D12"}:
        frame, _ = multi.draw_from_seed(multi.SCENARIO, 1500, 47610)
        full = multi.fit_cleverly(
            frame,
            multi.SCENARIO,
            reduced_crossfit="pooled" if row == "D02" else "foldwise",
        )
    elif row == "D09":
        frame, _ = randomized.draw_from_seed(randomized.SCENARIO, 1500, 47610)
        full = randomized.fit_cleverly(frame, simultaneous=False)
    else:
        scenario = {
            "D10.outcome": composite.OBSERVATIONAL,
            "D10.outcome_treatment": composite.BINARY,
            "D10.three_arm": composite.THREE_ARM,
        }[row]
        frame, _ = composite.draw_from_seed(scenario, 8000, 47610)
        full = composite.fit_cleverly(frame, composite.LAWS[scenario], simultaneous=False)
    _compare_refit(full, row)


@pytest.mark.parametrize("form", ["targeted", "one_step"])
@pytest.mark.parametrize("repeats", [1, 5])
def test_known_mechanism_adaptive_iptw(form: str, repeats: int) -> None:
    from tests.studies import adaptive_iptw_repeats as repeated
    from tests.studies import canonical_adaptive_iptw as study
    from tests.unit.test_point_contrast_support import _repeated_ratios

    sample = study.draw_frame("pd", 1200, 47610)
    row = f"AI.known_arms.{form}"
    full = repeated.fit_pd_repeats(sample, len(sample), 0, form=form, repeats=repeats)
    if repeats == 1:
        _compare_refit(full, row)
    else:
        estimator = copy(full.estimator)
        estimator.estimands = PAIR
        means = estimator.fit(full.data).single()
        _repeated_ratios(means, full, row + ".repeated")


@pytest.mark.parametrize(
    "row,reference",
    [
        ("C11.binary", None),
        ("C11.stacked", None),
        ("C11.weighted", None),
        ("C11.k_arms", "0"),
        ("C11.k_arms", "1"),
    ],
)
def test_corrected_score_stacks(row: str, reference: str | None) -> None:
    from tests.studies import canonical_ctmle_oat_per_arm_parametric_extensions as controls

    weighted = row == "C11.weighted"
    multi = reference is not None
    law = "three_arm_active" if multi else "binary_active_weighted" if weighted else "binary_active"
    sample = controls.sample(law, 6000 if multi else 1500, 47610)
    settings = controls.Fit(
        "main",
        ("ey", "ate", "rr", "or") if multi else TARGETS,
        k=3 if multi else 2,
        cross_fit=row == "C11.stacked",
        reference=reference,
        weighted=weighted,
    )
    full = controls.fit_cleverly(sample, settings)
    _compare_refit(full, row)
