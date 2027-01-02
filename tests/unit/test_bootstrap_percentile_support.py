"""Evidence boundaries for full-refit percentile intervals on aligned draws."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly._support import (
    RATE_CONDITION_SENTENCE,
    Classification,
    outcome_conditions,
    support_for,
)
from cleverly.inference.bootstrap import BootstrapResult
from cleverly.inference.results import _PERCENTILE_SETTINGS, attach_bootstrap
from tests.studies.support_cases import CASES, classification
from tests.unit.test_bootstrap_intervals import _binary_ate
from tests.unit.test_ltmle_bootstrap import canonical_boot


@pytest.fixture(scope="module")
def fitted() -> Any:
    return canonical_boot()


def _binary(estimands: tuple[str, ...] = ("ate",), known: bool = False) -> Classification:
    cell = "ate__known_g__q_wrong__percentile" if known else "boot_ate_point_tmle"
    case = next(c for c in CASES if c.cell == cell)
    estimator, data, measured = case.build()
    assert tuple(measured) == ("ate",)
    estimator.outcome_learner = LogisticRegression()
    estimator.treatment_learner = LogisticRegression()
    found = classification(replace(case, build=lambda: (estimator, data, estimands)))
    assert found.row is not None and found.row.id == case.row
    assert cell in found.row.cells and case.slug in found.row.evidence
    return found


@pytest.fixture(
    scope="module",
    params=["T01.binary", "T31", "T49.in_sample", "T50.in_sample", "G01", "G11.nodes4"],
)
def eligible(request: pytest.FixtureRequest) -> Classification:
    row = request.param
    if row in ("T01.binary", "T31"):
        found = _binary(known=row == "T31")
    else:
        found = classification(next(c for c in CASES if c.row == row))
    assert found.row is not None and found.row.id == row
    assert support_for(found, "influence_curve", kind="bootstrap").label == "supported"
    return found


@pytest.fixture(scope="module")
def setting_fit(eligible: Classification, fitted: Any) -> Any:
    assert eligible.row is not None
    if eligible.row.id in ("T01.binary", "T31"):
        return _binary_ate(0, known=eligible.row.id == "T31")
    return fitted


def _attach(
    fitted: Any,
    found: Classification,
    n: int = 200,
    alpha: float = 0.05,
    usable: int | None = None,
    failed: int = 0,
) -> Any:
    # Reuse a scalar estimate as the carrier. Classification and level are
    # independent inputs to the same attachment used by both estimators.
    name = next(iter(fitted.estimates))
    values = np.linspace(0.1, 0.8, n - failed)
    if usable is not None:
        values[usable:] = np.nan
    raw = BootstrapResult({name: values}, n, failed, "iid", {name: np.full_like(values, np.nan)})
    result = replace(
        fitted, config=replace(fitted.config, alpha_sig=alpha), estimates={name: fitted[name]}
    )
    return attach_bootstrap(result, raw, classification=found)[name].bootstrap


@pytest.mark.parametrize(
    "n,usable", [(200, 0), (200, 1), (200, 199), *((n, n) for n in [2, 3, 20, 199, 200, 201, 1000])]
)
@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01, 0.05 + 1e-12, 1 - 0.95])
def test_only_complete_measured_intervals_retain_support(
    setting_fit: Any, eligible: Classification, n: int, usable: int, alpha: float
) -> None:
    summary = _attach(setting_fit, eligible, n, alpha, usable)
    assert (summary.n_requested, summary.n_replicates, summary.n_failed_refits) == (n, usable, 0)
    assert summary.level == 1 - alpha
    assert not summary.diagnostic
    if usable < 2:
        assert np.isnan(summary.ci).all()
        assert "Fewer than two" in summary.support.reason
    else:
        # Equally spaced draws make interpolation linear in the quantile.
        width = 0.7 * (usable - 1) / (n - 1)
        assert summary.ci == pytest.approx((0.1 + width * alpha / 2, 0.1 + width * (1 - alpha / 2)))
    original = support_for(eligible, "influence_curve", kind="bootstrap")
    record = summary.support
    if n == usable == 200 and alpha in (0.05, 1 - 0.95):
        assert record == original
        return
    assert record.label == "experimental"
    assert record.row == original.row and record.limits == original.limits
    assert not record.evidence
    assert "covers this configuration" not in record.reason
    assert RATE_CONDITION_SENTENCE in record.reason
    assert outcome_conditions(record.reason) == outcome_conditions(original.reason)
    noun = "refit" if usable == 1 else "refits"
    assert f"{usable} usable {noun} out of {n} requested" in record.reason
    assert "200 requested" in record.reason
    if alpha == 0.05 + 1e-12:
        assert "requested at 95% confidence" not in record.reason


def test_a_missing_setting_fails_closed(
    setting_fit: Any, eligible: Classification, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert eligible.row is not None
    monkeypatch.delitem(_PERCENTILE_SETTINGS, eligible.row.id)
    assert _attach(setting_fit, eligible).support.label == "experimental"


@pytest.mark.parametrize("estimands", [("rr",), ("ate", "rr")])
def test_a_ratio_cannot_inherit_the_ate_license(estimands: tuple[str, ...]) -> None:
    found = _binary(estimands)
    record = _attach(_binary_ate(0, estimands=estimands), found).support
    assert record.label == "experimental" and "P1 only" in record.reason


def test_a_missing_row_cannot_license_the_measured_setting(
    setting_fit: Any, eligible: Classification
) -> None:
    missing = _attach(setting_fit, replace(eligible, row=None)).support
    assert missing.label == "experimental" and "No registered study" in missing.reason


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("name", ["ey0", "ey1"])
def test_level_reason_survives_other_settings_and_incomplete_draws(known: bool, name: str) -> None:
    fit = _binary_ate(0, estimands=(name,), known=known)
    found = _binary((name,), known)
    for n, alpha, usable, failed in (
        (199, 0.05, 199, 0),
        (200, 0.1, 200, 0),
        (200, 0.05, 199, 1),
        (200, 0.05, 199, 0),
    ):
        summary = _attach(fit, found, n, alpha, usable, failed)
        assert (summary.n_requested, summary.n_replicates, summary.n_failed_refits) == (
            n,
            usable,
            failed,
        )
        record = summary.support
        assert record.label == "experimental" and not record.evidence
        assert f"percentile interval for {name}." in record.reason
        assert "The study checked" not in record.reason and "study 200" not in repr(summary)
        if usable < n:
            assert f"{name} has 199 usable refits out of 200 requested" in record.reason
            assert f"{failed} failed refit" in record.reason
            assert "may select the refits" in record.reason


def _reattach(fitted: Any, values: dict[str, np.ndarray]) -> Any:
    raw = replace(
        fitted.bootstrap,
        draws=values,
        std_errors={name: fitted.bootstrap.std_errors[name] for name in values},
    )
    return attach_bootstrap(
        fitted, raw, classification=classification(next(c for c in CASES if c.row == "G01"))
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_finite_counts_are_per_target_even_in_one_fit(fitted: Any, bad: float) -> None:
    first, second, *_ = fitted.estimates
    values = {name: v.copy() for name, v in fitted.bootstrap.draws.items()}
    values[second][5] = bad
    result = _reattach(fitted, values)
    assert result[first].bootstrap.support.label == "supported"
    assert result[second].bootstrap.support.label == "experimental"
    report = result.summary()
    table = next(t for t in report.tables if (t.title or "").startswith("Bootstrap ("))
    assert "usable replicates" not in table.title
    counts = {row[0].value: row[-1].value for row in table.rows}
    assert counts[first] == 200 and counts[second] == 199
    assert f"{second} has 199 usable refits" in " ".join(str(report).split())
    assert "may select the refits" in result[second].bootstrap.support.reason


def test_a_wholly_absent_precollected_key_is_still_reported(fitted: Any) -> None:
    first, second, *_ = fitted.estimates
    result = _reattach(fitted, {first: fitted.bootstrap.draws[first]})
    for pairs in (result.bootstrap.draws, result.bootstrap.std_errors):
        assert pairs[second].shape == (200,)
        assert np.isnan(pairs[second]).all()
    derived = result.contrast(lambda p: p[0] - p[1], [first, second])
    for estimate in (result[second], derived):
        assert estimate.bootstrap.n_replicates == 0
        assert estimate.bootstrap.support.label == "experimental"
        assert np.isnan(estimate.bootstrap.ci).all()
        assert "Fewer than two" in estimate.bootstrap.support.reason


@pytest.mark.parametrize("omissions,loss", [((), 1), ((0, 0), 0), ((0, 1), 0), ((0, 1), 1)])
def test_named_inputs_and_transformation_losses_are_distinct(
    fitted: Any, omissions: tuple[int, ...], loss: int
) -> None:
    names = list(fitted.estimates)[:2]
    values = {name: v.copy() for name, v in fitted.bootstrap.draws.items()}
    for name, i in zip(names, omissions, strict=False):
        values[name][i] = np.nan
    result = _reattach(fitted, values)

    def difference(p: Any) -> float:
        return np.inf if loss and p[0] == values[names[0]][4] else float(p[0] - p[1])

    derived = result.contrast(difference, names, name="gap")
    incomplete = len(set(omissions))
    usable = 200 - incomplete - loss
    summary = derived.bootstrap
    assert summary.support.label == "experimental"
    assert (summary.n_requested, summary.n_replicates, summary.n_failed_refits) == (200, usable, 0)
    assert derived.to_dict()["bootstrap_n_failed"] == 0
    for text in [
        summary.support.reason,
        " ".join(derived.to_dict()["bootstrap_assumptions"]),
        str(derived.summary()),
        str(summary.summary()),
    ]:
        clean = " ".join(text.split())
        assert f"gap has {usable} usable refits out of 200 requested at 95% confidence" in clean
        assert "For gap there were 0 failed refits" in clean
        assert f"{incomplete} incomplete input row" in clean
        assert f"{loss} additional nonfinite transformation" in clean
        if omissions:
            for name in names:
                assert (
                    f"{name} has 199 usable refits out of 200 requested at 95% confidence" in clean
                )


def test_a_missing_row_and_unclassified_parents_cannot_license_a_contrast(fitted: Any) -> None:
    from cleverly._support import UNCLASSIFIED, Support

    names = list(fitted.estimates)[:2]
    for support in (
        UNCLASSIFIED,
        Support("supported", "Missing row."),
        Support("experimental", "Restricted.", ("X1",), limits=("Input limit.",)),
    ):
        estimates = {
            name: replace(e, bootstrap=replace(e.bootstrap, support=support))
            for name, e in fitted.estimates.items()
        }
        result = replace(fitted, estimates=estimates)
        summary = result.contrast(lambda p: p[0] - p[1], names, name="gap").bootstrap
        assert summary.n_replicates == 200
        assert summary.support.label == "experimental"
        assert summary.support.limits == support.limits
        if support.label == "experimental":
            assert support.reason in summary.support.reason
            assert summary.support.evidence == support.evidence
            for name in names:
                assert f"{name} has 200 usable refits" in summary.support.reason
