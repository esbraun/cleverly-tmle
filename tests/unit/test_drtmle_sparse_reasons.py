"""A DR-TMLE warning must survive every reconstruction without inventing a shortfall."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cleverly import _support
from cleverly._inference_status import (
    DRTMLE_SPARSE_REASON,
    DRTMLE_UNAVAILABLE_REASON,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
)
from cleverly._summary import vocabulary
from cleverly._summary._estimates import plain_status_reason
from cleverly.assessment import _nuisance_item
from cleverly.estimators._arm_leverage import ArmCount, _with_dr_support, with_arm_leverage
from cleverly.estimators.base import CVTargeting
from cleverly.estimators.tmle import _carry_support
from cleverly.inference.bootstrap import BootstrapResult
from cleverly.inference.results import attach_bootstrap
from cleverly.validation.nuisance import _nuisance_diagnostics
from tests import discrete_law as law
from tests.unit.test_influence_gateaux_drtmle import _fit


@pytest.fixture(scope="module")
def base() -> Any:
    return _fit(np.full_like(law.G_EXACT, 0.5), law.Q_EXACT, ("g",))


def _flagged(base: Any, case: str) -> tuple[Any, _support.Classification]:
    """Replay the postprocessor alone, with known counts and a flat design check."""
    classification = _support.classify(base.estimator, base.data, tuple(base.estimates))
    # Make both levels unmeasured so a ratio can read the pre-target records.
    template = next(r for r in _support.registered_rows() if r.key.engine == ("drtmle",))
    row = replace(template, key=classification.key, targets=())
    classification = replace(classification, row=row)
    data = base.data
    levels = {key: replace(base[key], leverage=None) for key in ("ey1", "ey0")}
    count = 12.0 if case == "mixed" else 430.0
    raw = ArmCount(count, count, count, False, ())
    estimates = with_arm_leverage(
        levels, [dict.fromkeys(levels, raw)], cross_fit=True, classification=classification
    )
    assert estimates["ey1"].leverage.label_count == count
    flat = np.full(data.n, 2.0)
    k = flat.copy()
    treated = np.asarray(data.treatment) == 1
    k[np.flatnonzero(treated)[0]] *= 6
    effective = np.sum(k[treated] ** 2) ** 2 / np.sum(k[treated] ** 4)
    assert effective > 20
    assert np.sqrt(1 / effective - 1 / treated.sum()) > 0.07
    corrected = {0.0: flat, 1.0: "missing reduction" if case == "missing" else k}
    draws = [(corrected, {0.0: flat, 1.0: flat})]
    reported = _with_dr_support(estimates, data, 0.0, draws, True, classification)
    for name, estimate in estimates.items():
        assert reported[name].std_error == estimate.std_error
        assert reported[name].psi == estimate.psi
        assert reported[name].influence_curve is estimate.influence_curve
    return replace(base, estimates=reported), classification


@pytest.mark.parametrize("case", ["coefficient", "missing", "mixed"])
def test_distinct_reasons_survive_the_consumers(base: Any, case: str) -> None:
    result, classification = _flagged(base, case)
    estimate = result["ey1"]
    assert estimate.inference == SPARSE_ARM_STATUS
    measured = STATUS_RECORDS[SPARSE_ARM_STATUS].shown_reason
    assert measured is not None
    missing = case == "missing"
    marker = DRTMLE_UNAVAILABLE_REASON if missing else DRTMLE_SPARSE_REASON
    other = DRTMLE_SPARSE_REASON if missing else DRTMLE_UNAVAILABLE_REASON
    plain = plain_status_reason(estimate)
    assert (vocabulary.DRTMLE_UNAVAILABLE if missing else vocabulary.DRTMLE_SPARSE) in plain
    assert ("widens its interval" in plain) == (case == "mixed")
    assert ("inverse-propensity" in plain) == (case == "mixed")
    (detail,) = [n for n in estimate.support._sparse_notes if "DR-TMLE" in n]
    assert "corrected outcome coefficient" in detail
    assert ("missing reduction" in detail) == missing
    assert ("threshold 0.07" in detail) != missing
    assert estimate.support.row_record is not None
    band = _support.band_support(
        classification,
        SPARSE_ARM_STATUS,
        [e.support for e in result.estimates.values()],
        options=("mammen", "logit", "t"),
        shape="repeated",
    )
    assert "t band" in band.reason
    # Fixed draws exercise support reconstruction without any refits.
    bootstrap = BootstrapResult(
        {name: e.psi + np.linspace(-0.02, 0.02, 20) for name, e in result.estimates.items()},
        20,
        0,
        "row",
    )
    attached = attach_bootstrap(
        result, bootstrap, classification=classification, experimental_reason="Additional caveat."
    )
    summary = attached["ey1"].bootstrap
    assert "Additional caveat." in summary.support.reason
    ratio = attached.ratio("ey1", "ey0")
    assert ratio.inference == SPARSE_ARM_STATUS
    assert ratio.bootstrap is not None
    for support in (
        estimate.support,
        estimate.support.row_record,
        band,
        summary.support,
        ratio.support,
        ratio.bootstrap.support,
    ):
        assert support.label == "experimental"
        assert support.reason.count(marker) == 1
        assert other not in support.reason
        assert support.reason.count(detail) == 1
        assert support.reason.count(measured) == int(case == "mixed")
        assert support.reason.count("about 12 effective rows") == int(case == "mixed")
    # A fit-level note is available when every reported target has the sparse status.
    single = replace(result, estimates={"ey1": estimate})
    report = _nuisance_diagnostics(single, weight_reading=False)
    assert "corrected outcome coefficients" in report.inference_note
    assert "support check is unavailable" in report.inference_note
    assessment = _nuisance_item(report, single)
    assert assessment.detail.count(marker) == assessment.detail.count(detail) == 1
    assert assessment.detail.count(measured) == int(case == "mixed")


def test_only_supported_copies_take_the_final_support(base: Any) -> None:
    result, _ = _flagged(base, "coefficient")
    final = replace(result["ey1"], name="ate")
    original = base["ate"]
    assert original.components is not None
    copy = replace(original, support=_support.Support("supported", "Covered."))
    own = replace(original, support=_support.Support("experimental", "Separate caveat."))
    draw = replace(base.repeats[0], estimates={"ate": copy})
    side = CVTargeting(
        2, (500, 500), {}, {}, {}, {}, "pooled", pooled={"ate": copy}, fold_evaluated={"ate": own}
    )
    carried = _carry_support(
        replace(base, estimates={"ate": final}, repeats=(draw,), extra={"cv_tmle": side})
    )
    reports = carried.extra["cv_tmle"]
    assert reports.fold_evaluated["ate"] is own
    for item in (carried.repeats[0].estimates["ate"], reports.pooled["ate"]):
        assert item.support is final.support
        assert item.inference == copy.inference != final.inference
        assert item.components is copy.components
        assert item.influence_curve is copy.influence_curve
        assert item.psi == copy.psi
        assert item.variance == copy.variance


@pytest.mark.parametrize("levels", [(-1, 0), ("early & often", "late")])
@pytest.mark.parametrize("unavailable", [False, True])
def test_contrast_and_band_name_the_original_arm(
    base: Any, levels: tuple[Any, Any], unavailable: bool
) -> None:
    data = replace(base.data, treatment_levels=levels)
    classification = _support.classify(base.estimator, data, ("ate",))
    flat = np.ones(data.n)
    affected = flat.copy()
    affected[np.flatnonzero(data.treatment == 0)[0]] = 100
    corrected = {0.0: "missing reduction" if unavailable else flat, 1.0: flat}
    calibrated = {0.0: affected, 1.0: flat}
    estimates = _with_dr_support(
        {"ate": base["ate"]}, data, 0.0, [(corrected, calibrated)], True, classification
    )
    contrast = estimates["ate"]
    assert contrast.inference == SPARSE_ARM_STATUS
    band = _support.band_support(
        classification,
        contrast.inference,
        [contrast.support],
        options=("mammen", "logit", "t"),
        shape="repeated",
    )
    source = "corrected outcome coefficient" if unavailable else "calibrated inverse propensity"
    for support in (contrast.support, band):
        assert f"arm {levels[0]} on draw 1 ({source}," in support.reason
