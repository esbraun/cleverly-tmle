"""Every result that reports estimates frames them with the same columns (X148-F2).

A reader who moves from one result to another reads the same column for the estimate, its
standard error, its interval and its support label. ``ParameterEstimate.to_dict`` defines
those columns, and an estimate whose inference is not its influence curve names its status in
``inference``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import pytest

from cleverly.utils.frames import columns_of, frame_from_dict

SHARED = ("estimand", "psi", "cautions", "caution_counts", "assumptions")
WITH_INFERENCE = ("std_err", "ci_lower", "ci_upper", "p_value")


def _point() -> Any:
    from tests.unit.summary_fixtures.point_tmle import single_ate

    return single_ate()


def _dose() -> Any:
    from tests.unit.summary_fixtures.dose_response import direct

    return direct()


def _mediation() -> Any:
    from tests.unit.summary_fixtures.mediation import study

    return study()


def _blip() -> Any:
    from tests.unit.summary_fixtures.longitudinal_records import blip_projection

    return blip_projection()


def _longitudinal() -> Any:
    from tests.unit.summary_fixtures.longitudinal import means

    return means()


def _adaptive() -> Any:
    from tests.unit.summary_fixtures.trial import atmle

    return atmle()


FAMILIES: dict[str, Callable[[], Any]] = {
    "point": _point,
    "dose_response": _dose,
    "mediation": _mediation,
    "blip": _blip,
    "longitudinal": _longitudinal,
    "adaptive": _adaptive,
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_estimate_frame_has_the_shared_columns(family: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = FAMILIES[family]()
    frame = result.to_frame()
    columns = set(frame.columns)
    assert set(SHARED) <= columns, sorted(columns)
    if any(estimate.supplies_inference for estimate in result.estimates.values()):
        assert set(WITH_INFERENCE) <= columns, sorted(columns)
    if any(estimate.inference != "influence_curve" for estimate in result.estimates.values()):
        assert "inference" in columns, sorted(columns)
    assert len(frame) == len(result.estimates)
    assert set(frame["estimand"]) == {estimate.name for estimate in result.estimates.values()}


def test_the_dose_frame_keeps_its_curve_columns() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _dose()
    frame = result.to_frame(backend="pandas")
    for column in ("bandwidth", "dose", "band_lower", "band_upper", "rows", "kish", "low_support"):
        assert column in frame.columns, column
    first = result.pair_support[0]
    estimate = result.estimates[first.name]
    assert frame["psi"].iloc[0] == estimate.psi
    assert frame["band_lower"].iloc[0] == result.band.bands[first.name][0]


def test_a_column_of_text_is_null_where_a_row_has_none() -> None:
    """Polars refuses a list of text and ``nan``, so only a numeric column takes ``nan``."""
    rows = [{"support": "supported", "psi": 0.1}, {"support": "experimental", "reason": "wide"}]
    columns = columns_of(rows)
    assert list(columns) == ["support", "psi", "reason"]
    assert columns["reason"] == [None, "wide"]
    assert columns["psi"][0] == 0.1 and math.isnan(columns["psi"][1])
    frame = frame_from_dict(columns, backend="polars")
    assert frame["reason"].null_count() == 1
