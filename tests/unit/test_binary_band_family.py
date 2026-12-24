"""The cross-fitted binary band's support belongs to its scored joint family."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly._support import Classification, Support, band_support
from cleverly._support_rows import POINT_ROWS
from cleverly.estimators import TMLE
from tests.studies import default_bands
from tests.studies.default_band_properties import SOURCES

SEVEN = default_bands.ESTIMANDS
EXTRA = ("ey_obs", "par", "paf")


def sample():
    return default_bands.draw_from_seed(default_bands.SCENARIO, 1000, 78037)[0]


def fit(**kwargs: Any):
    frame = sample()
    return (
        TMLE(
            outcome_learner=LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs"),
            treatment_learner=LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs"),
            random_state=0,
            **kwargs,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=[c for c in frame if c.startswith("W")])
        .single()
    )


@pytest.fixture(scope="module")
def anchor():
    return SOURCES["default_fit"].fit(sample())


def check_members(result, names):
    band = result.simultaneous
    assert set(result.estimates) == set(band.bands) == set(names)
    assert np.isfinite(band.critical_value) and band.critical_value > 0
    for name, (low, high) in band.bands.items():
        assert np.isfinite([low, high]).all() and low < high
        estimate = result.estimates[name]
        assert estimate.inference == "influence_curve"
        assert estimate.support.label == "supported"
        assert estimate.support.row == "T02.binary"
    if "paf" in names:
        assert band.scales["paf"] == "identity"


def check_pair(anchor, result, assignment):
    expected = anchor.repeats[0].folds.assignment
    np.testing.assert_array_equal(np.unique(expected, return_counts=True)[1], [100] * 10)
    np.testing.assert_array_equal(assignment, expected)
    columns = ["psi", "std_err", "ci_lower", "ci_upper"]
    first, second = (r.to_frame().set_index("estimand") for r in (anchor, result))
    np.testing.assert_allclose(
        first.loc[list(SEVEN), columns],
        second.loc[list(SEVEN), columns],
        rtol=0,
        atol=1e-10,
        equal_nan=False,
    )


def limits(result):
    return np.array([result.simultaneous.bands[name] for name in SEVEN])


def check_exports(result):
    band = result.simultaneous
    record = band.support
    frame = result.to_frame().set_index("estimand")
    assert set(frame["support"]) == {"supported"}
    for table, prefix in (
        (frame, "simultaneous_"),
        (band.to_frame("pandas").set_index("estimand"), ""),
    ):
        assert set(table.index) == set(band.bands)
        assert set(table[prefix + "support"]) == {record.label}
        assert set(table[prefix + "support_reason"]) == {record.reason}
        assert set(table[prefix + "support_limits"]) == {";".join(record.limits)}
        assert set(table[prefix + "support_evidence"]) == {";".join(record.evidence)}
        for name, pair in band.bands.items():
            assert tuple(table.loc[name, [prefix + "lower", prefix + "upper"]]) == pair


@pytest.mark.parametrize("names", [SEVEN, SEVEN[::-1]])
def test_measured_family_in_any_order(anchor, names):
    explicit = fit(estimands=names)
    for result in (anchor, explicit):
        check_members(result, SEVEN)
        assert result.simultaneous.support.label == "supported"
        assert result.simultaneous.n_replicates == 10000
        check_exports(result)
    check_pair(anchor, explicit, explicit.repeats[0].folds.assignment)
    np.testing.assert_allclose(limits(explicit), limits(anchor), rtol=0, atol=1e-10)


@pytest.mark.parametrize("added", [("ey_obs",), ("par",), ("paf",), EXTRA, EXTRA[::-1]])
def test_joint_limits_change_on_the_same_folds(anchor, added):
    result = fit(estimands=SEVEN + added)
    check_members(result, SEVEN + added)
    band = result.simultaneous
    assert (band.kind, band.band_scale, band.reference) == ("mammen", "logit", "normal")
    assert (band.n_replicates, band.alpha) == (10000, 0.05)
    check_pair(anchor, result, result.repeats[0].folds.assignment)
    assert np.max(np.abs(limits(result) - limits(anchor))) > 1e-8
    assert band.support.label == "experimental"
    assert all(name in band.support.reason for name in added)
    check_exports(result)
    for detail in ("short", "full"):
        for view in (result, band):
            note = view.summary(detail=detail).note("simultaneous_bands").text
            assert "target 95% joint coverage" in note and "cover all" not in note
            assert all(name in note for name in added)


def test_band_note_keeps_member_details_once_without_changing_the_record(anchor):
    opening = 'No study covers this fit. The arm is "A. A.". Its effective count is 38.5.'
    detail = "The interval has no leverage correction."
    other = opening.replace("38.5", "38.6")
    # The schedules and intensity report has its own band gap before the
    # repeated sparse-arm explanation and the member-specific count.
    gap = "The validation study licenses no simultaneous band for this estimate."
    sparse = (
        "The inverse-propensity weights of an arm this estimate reads sit on few "
        "effective rows, or mostly on one row or cluster, where no validation study "
        "supports the interval."
    )
    count = "The smallest count is about 93 (floor 160)."
    for reason, expected in (
        (f"{gap} {sparse} {sparse} {count}", f"{gap} {sparse} {count}"),
        (f"{gap} {opening} {opening} {detail}", f"{gap} {opening} {detail}"),
        ('Arm "X. A. A. Y".', 'Arm "X. A. A. Y".'),
        (f"{opening} {opening} {detail}", f"{opening} {detail}"),
        (f"{opening} {other} {detail}", f"{opening} {other} {detail}"),
        ("The count is 38. The count is 38.5.", "The count is 38. The count is 38.5."),
    ):
        record = Support("experimental", reason)
        band = replace(anchor.simultaneous, support=record)
        result = replace(anchor, simultaneous=band)
        for view in (result, band):
            note = view.summary().note("simultaneous_bands").text
            assert note.partition("rows. ")[2] == expected
        assert band.support.reason == reason


def test_pair_checks_detect_a_shift_and_a_deletion(anchor):
    with pytest.raises(AssertionError):
        check_pair(anchor, anchor, np.roll(anchor.repeats[0].folds.assignment, 1))
    with pytest.raises(AssertionError):
        check_members(anchor, SEVEN[:-1])


@pytest.mark.parametrize("replacement", [(), ("par",)])
def test_subset_and_equal_size_substitution(replacement):
    names = SEVEN[:-1] + replacement
    result = fit(estimands=names)
    check_members(result, names)
    record = result.simultaneous.support
    assert record.label == "experimental"
    assert "omits or" in record.reason
    if replacement:
        assert "adds par" in record.reason


def test_the_ten_member_source_is_in_sample():
    ordinary = SOURCES["ordinary_binary"].fit(sample())
    assert not ordinary.config.cross_fit
    assert set(ordinary.simultaneous.bands) == set(SEVEN + EXTRA)
    assert ordinary.estimates["ate"].support.row == "T01.binary"


def test_the_returned_family_counts_after_filtering(monkeypatch):
    module = import_module("cleverly.estimators.tmle")
    monkeypatch.setattr(module, "band_member", lambda e: e.name != "rr")
    result = fit()
    assert "rr" in result.estimates and "rr" not in result.simultaneous.bands
    assert result.simultaneous.support.label == "experimental"
    assert "omits rr" in result.simultaneous.support.reason
    assert "leave out rr" in result.summary().note("simultaneous_bands").text


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"n_multiplier": 9999}, "9,999"),
        ({"alpha_sig": 0.1}, "95%"),
        ({"band_reference": "t"}, "band_reference='t'"),
        ({"multiplier_kind": "rademacher"}, "multiplier_kind='rademacher'"),
        ({"band_scale": "identity"}, "band_scale='identity'"),
    ],
)
def test_other_requirements_still_apply(settings, reason):
    result = fit(**settings)
    check_members(result, SEVEN)
    record = result.simultaneous.support
    assert record.label == "experimental" and reason in record.reason
    if "alpha_sig" in settings:
        for detail in ("short", "full"):
            note = result.summary(detail=detail).note("simultaneous_bands").text
            assert "target 90% joint coverage" in note and "95%" in note


def test_draw_threshold_and_combined_reasons():
    assert fit(n_multiplier=10001).simultaneous.support.label == "supported"
    record = fit(estimands=SEVEN + EXTRA, n_multiplier=9999, alpha_sig=0.1).simultaneous.support
    assert record.label == "experimental"
    assert all(text in record.reason for text in ("10,000", "9,999", "adds", "95%"))


def test_missing_duplicate_and_unmatched_members_fail_closed(anchor):
    row = next(row for row in POINT_ROWS if row.id == "T02.binary")
    classification = Classification(row.key, row=row)
    records = [anchor.estimates[name].support for name in SEVEN]

    def classify(members, **metadata):
        return band_support(classification, "influence_curve", members, draws=10000, **metadata)

    assert classify(records).label == "experimental"
    assert classify(records, names=SEVEN).label == "experimental"
    assert classify(records, alpha=0.05).label == "experimental"
    assert classify(records, names=SEVEN, alpha=0.05).label == "supported"
    assert classify(records[:-1], names=SEVEN, alpha=0.05).label == "experimental"
    assert (
        classify(records + records[:1], names=SEVEN + SEVEN[:1], alpha=0.05).label == "experimental"
    )
    records[0] = Support("experimental", "Unmeasured member.")
    combined = classify(records, names=SEVEN, alpha=0.05)
    assert combined.label == "experimental" and "Unmeasured member." in combined.reason
