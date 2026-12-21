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
from tests.unit.test_ltmle_bootstrap import canonical_boot


@pytest.fixture(scope="module")
def fitted() -> Any:
    return canonical_boot()


def _binary(estimands: tuple[str, ...] = ("ate",), known: bool = False) -> Classification:
    cell = "ate__known_g__q_wrong__percentile" if known else "boot_ate_point_tmle"
    case = next(c for c in CASES if c.cell == cell)
    estimator, data, _ = case.build()
    estimator.outcome_learner = LogisticRegression()
    estimator.treatment_learner = LogisticRegression()
    return classification(replace(case, build=lambda: (estimator, data, estimands)))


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


def _attach(
    fitted: Any, found: Classification, n: int = 200, alpha: float = 0.05, usable: int | None = None
) -> Any:
    # Reuse a scalar estimate as the carrier. Classification and level are
    # independent inputs to the same attachment used by both estimators.
    name = next(iter(fitted.estimates))
    values = np.linspace(0.1, 0.8, n)
    if usable is not None:
        values[usable:] = np.nan
    raw = BootstrapResult({name: values}, n, 0, "iid", {name: np.full(n, np.nan)})
    result = replace(
        fitted, config=replace(fitted.config, alpha_sig=alpha), estimates={name: fitted[name]}
    )
    return attach_bootstrap(result, raw, classification=found)[name].bootstrap


@pytest.mark.parametrize(
    "n,usable", [(200, 0), (200, 1), (200, 199), *((n, n) for n in [2, 3, 20, 199, 200, 201, 1000])]
)
@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.01, 0.05 + 1e-12, 1 - 0.95])
def test_only_complete_measured_intervals_retain_support(
    fitted: Any, eligible: Classification, n: int, usable: int, alpha: float
) -> None:
    summary = _attach(fitted, eligible, n, alpha, usable)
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
    assert f"{usable} usable refits out of {n} requested" in record.reason
    assert "200 requested" in record.reason
    if alpha == 0.05 + 1e-12:
        assert "requested at 95% confidence" not in record.reason


def test_a_missing_setting_fails_closed(
    fitted: Any, eligible: Classification, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert eligible.row is not None
    monkeypatch.delitem(_PERCENTILE_SETTINGS, eligible.row.id)
    assert _attach(fitted, eligible).support.label == "experimental"


@pytest.mark.parametrize("estimands", [("rr",), ("ate", "rr")])
def test_a_ratio_cannot_inherit_the_ate_license(fitted: Any, estimands: tuple[str, ...]) -> None:
    found = _binary(estimands)
    assert "P1 only" in _attach(fitted, found).support.reason
    missing = _attach(fitted, replace(found, row=None)).support
    assert missing.label == "experimental" and "No registered study" in missing.reason
