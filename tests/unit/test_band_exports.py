"""Every result table that prints a simultaneous band's limits prints the band's own label.

A band can be experimental where each of its estimates is supported: an unmeasured multiplier or
scale, or too few draws, changes the band's label and no row's. A reader who holds only the table
must see that, so each table carries ``<prefix>_support`` and its reason, evidence and limits
beside ``<prefix>_lower`` and ``<prefix>_upper`` (X205, X270, X272). The targeting curve's table
is the exception: it holds no band label to print.
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import pkgutil
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import cleverly
from cleverly.dose_response import DoseResponse
from cleverly.estimators import TMLE
from cleverly.estimators.dose_response import DOSE_RESPONSE_BAND_DRAWS
from cleverly.inference import simultaneous_bands

PARTS = ("support", "support_reason", "support_evidence", "support_limits")


def _columns(prefix: str) -> set[str]:
    return {f"{prefix}_{part}" for part in ("lower", "upper", *PARTS)}


def _quiet(build: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build()


def _pandas(frame: Any) -> pd.DataFrame:
    return frame if isinstance(frame, pd.DataFrame) else frame.to_pandas()


def _detached(frame: Any) -> pd.DataFrame:
    """The table as a reader without the fit gets it."""
    text = _pandas(frame).to_csv(index=False)
    return pd.read_csv(io.StringIO(text), float_precision="round_trip")


def _with_band(result: Any) -> Any:
    """``result`` with a band over its estimates, on a fixture that fits none."""
    if result.simultaneous is not None:
        return result
    # Few rows decide a coefficient of the blip fixture, which only a t band covers.
    band = simultaneous_bands(
        result.estimates, random_state=0, n_replicates=200, band_reference="t"
    )
    return dataclasses.replace(result, simultaneous=band)


def _check(frame: Any, band: Any, prefix: str, *, key: str = "estimand") -> tuple[int, int]:
    """Every row against ``band``, by name; returns the counts of covered and left-out rows."""
    covered = left_out = 0
    for row in _pandas(frame).to_dict("records"):
        shown = [row[f"{prefix}_{part}"] for part in PARTS]
        limits = (row[f"{prefix}_lower"], row[f"{prefix}_upper"])
        if row[key] not in band.bands:
            left_out += 1
            assert all(pd.isna(value) for value in (*shown, *limits)), row[key]
            continue
        covered += 1
        assert limits == pytest.approx(band.bands[row[key]], rel=1e-14), row[key]
        label, reason, evidence, stated = shown
        assert (label, reason) == (band.support.label, band.support.reason)
        assert ("" if pd.isna(evidence) else evidence) == ";".join(band.support.evidence)
        assert ("" if pd.isna(stated) else stated) == ";".join(band.support.limits)
    return covered, left_out


# --------------------------------------------------------------------- point treatment


def _point_data(n: int = 1_500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-0.6 * w)))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * w + 0.7 * a - 0.2))))
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def _point(**settings: Any) -> Any:
    estimator = TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        **{"cross_fit": False, "random_state": 0, **settings},
    )
    return _quiet(
        lambda: estimator.fit(_point_data(), outcome="Y", treatment="A", covariates=["W"]).single()
    )


@pytest.mark.parametrize(
    ("settings", "label"),
    [
        ({"cross_fit": True}, "supported"),
        ({}, "experimental"),
        ({"band_scale": "identity"}, "experimental"),
        ({"multiplier_kind": "rademacher"}, "experimental"),
        ({"g_bounds": (0.4, 0.6)}, "experimental"),
    ],
    ids=["default", "in-sample", "identity", "rademacher", "truncated"],
)
def test_the_point_frame_carries_the_label_of_its_band(
    settings: dict[str, Any], label: str, tmp_path: Any
) -> None:
    result = _point(**settings)
    band = result.simultaneous
    assert band.support.label == label
    rows = {estimate.support.label for estimate in result.estimates.values()}
    if label == "experimental" and "g_bounds" not in settings:
        # The mixed case: the row label alone would call these limits supported.
        assert rows == {"supported"}
    path = tmp_path / "fit.joblib"
    result.save(path)
    frames = (
        result.to_frame(),
        cleverly.load(path).to_frame(),
        _detached(result.to_frame()),
        _detached(band.to_frame().rename(columns=_BAND_FRAME)),
    )
    for frame in frames:
        assert _check(frame, band, "simultaneous") == (len(result.estimates), 0)
    assert set(result.to_frame()["support"]) == rows


#: The band's own table names its columns without a prefix.
_BAND_FRAME = {name: f"simultaneous_{name}" for name in ("lower", "upper", *PARTS)}


def test_the_band_columns_follow_the_name_and_not_the_order() -> None:
    result = _point()
    turned = dataclasses.replace(result, estimates=dict(reversed(result.estimates.items())))
    assert list(turned.to_frame()["estimand"]) == list(result.to_frame()["estimand"])[::-1]
    assert len(set(result.simultaneous.bands.values())) == len(result.estimates)
    assert _check(turned.to_frame(), result.simultaneous, "simultaneous")[1] == 0


def test_the_point_frame_leaves_out_what_the_band_leaves_out() -> None:
    result = _point()
    dropped = next(iter(result.estimates))
    kept = {name: pair for name, pair in result.simultaneous.bands.items() if name != dropped}
    band = dataclasses.replace(result.simultaneous, bands=kept)
    partial = dataclasses.replace(result, simultaneous=band)
    for frame in (partial.to_frame(), _detached(partial.to_frame())):
        assert _check(frame, band, "simultaneous") == (len(kept), 1)
    # The row keeps its own label.
    assert partial.to_frame()["support"].notna().all()


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_the_stacked_frame_keeps_each_level_with_its_own_band(backend: str) -> None:
    data = _point_data()
    data["Z"] = np.random.default_rng(1).binomial(1, 0.5, len(data))
    if backend == "polars":
        data = pytest.importorskip("polars").from_pandas(data)
    estimator = TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        intermediate_learner=LogisticRegression(),
        cross_fit=False,
        random_state=0,
    )
    fits = _quiet(
        lambda: estimator.fit(data, outcome="Y", treatment="A", covariates=["W"], intermediate="Z")
    )
    frame = _pandas(fits.to_frame())
    assert len(fits.levels) == 2
    for level in fits.levels:
        result = fits[level]
        rows = frame[frame["intermediate"] == level]
        assert _check(rows, result.simultaneous, "simultaneous") == (len(result.estimates), 0)
    bands = [fits[level].simultaneous.bands for level in fits.levels]
    assert bands[0] != bands[1]


def test_no_band_gives_no_band_column() -> None:
    result = _point(simultaneous=False)
    assert result.simultaneous is None
    assert not _columns("simultaneous") & set(result.to_frame().columns)


# ------------------------------------------------------------------------ longitudinal


def _left_out() -> Any:
    """A survival fit whose control arm holds constant nodes, which its band leaves out."""
    from tests.unit.test_event_free_node import _reported

    return _quiet(_reported)


def test_the_longitudinal_frames_leave_out_what_the_band_leaves_out(tmp_path: Any) -> None:
    result = _left_out()
    path = tmp_path / "fit.joblib"
    result.save(path)
    turned = dataclasses.replace(result, estimates=dict(reversed(result.estimates.items())))
    for fit in (result, cleverly.load(path), turned):
        for frame in (fit.to_frame(), _detached(fit.to_frame())):
            covered, left_out = _check(frame, result.simultaneous, "simultaneous")
            assert covered >= 2 and left_out >= 1
        covered, left_out = _check(fit.curve(), result.simultaneous, "band", key="parameter")
        assert covered >= 2 and left_out >= 1
    plain = dataclasses.replace(result, simultaneous=None)
    assert not _columns("simultaneous") & set(plain.to_frame().columns)
    assert not _columns("band") & set(plain.curve().columns)
    # The pointwise columns do not move.
    kept = list(plain.to_frame().columns)
    pd.testing.assert_frame_equal(_pandas(result.to_frame())[kept], _pandas(plain.to_frame()))


def test_the_survival_view_mirrors_the_band_as_it_mirrors_the_interval() -> None:
    result = _survival()
    seen = set()
    for row in _pandas(result.curve("survival")).to_dict("records"):
        if row["parameter"] not in result.simultaneous.bands:
            continue
        low, high = result.simultaneous.bands[row["parameter"]]
        expected = (1 - high, 1 - low) if row["scale"] == "level" else (-high, -low)
        assert (row["band_lower"], row["band_upper"]) == pytest.approx(expected, rel=1e-14)
        assert row["band_lower"] < row["psi"] < row["band_upper"]
        assert row["band_support"] == result.simultaneous.support.label
        seen.add(row["scale"])
    # Each branch of the map is exercised.
    assert seen == {"level", "difference"}


def _survival() -> Any:
    from tests.unit.test_event_free_node import _data, _estimator

    return _quiet(lambda: _estimator().fit(_data()))


def test_the_repeated_outcome_curve_carries_its_band() -> None:
    from tests.unit.summary_fixtures.longitudinal import repeated_outcome

    result = _with_band(_quiet(repeated_outcome))
    covered, left_out = _check(result.curve(), result.simultaneous, "band", key="parameter")
    assert (covered, left_out) == (len(result.estimates), 0)


# ------------------------------------------------------------------------- dose response

DOSES = DoseResponse(doses=(1.0, 2.5), bandwidths=(0.6, 1.0), support=(0.5, 4.5))


def _dose(**settings: Any) -> Any:
    from tests.unit.test_dose_response import _fit, _sample

    return _quiet(lambda: _fit(_sample(1200, 3), DOSES, **settings))


@pytest.mark.parametrize(
    ("settings", "rows", "band_label"),
    [
        ({}, "supported", "supported"),
        ({"n_replicates": 1_000}, "supported", "experimental"),
        ({"cross_fit": False}, "experimental", "experimental"),
    ],
    ids=["supported", "mixed", "experimental"],
)
def test_the_dose_frame_carries_the_label_of_its_band(
    settings: dict[str, Any], rows: str, band_label: str, tmp_path: Any
) -> None:
    result = _dose(**settings)
    assert {e.support.label for e in result.estimates.values()} == {rows}
    assert result.band.support.label == band_label
    path = tmp_path / "fit.joblib"
    result.save(path)
    for frame in (result.to_frame(), cleverly.load(path).to_frame(), _detached(result.to_frame())):
        assert _check(frame, result.band, "band") == (len(result.estimates), 0)
        assert set(_pandas(frame)["support"]) == {rows}
    # No limit holds the separator, so a reader splits the cell back into the limits.
    cell = _detached(result.to_frame())["band_support_limits"].iloc[0]
    assert tuple(cell.split(";")) == result.band.support.limits
    if "n_replicates" in settings:
        reason = _detached(result.to_frame())["band_support_reason"].iloc[0]
        assert f"{DOSE_RESPONSE_BAND_DRAWS:,}" in reason and "1,000" in reason
    said = "The band is experimental" in str(result.summary())
    assert said == (band_label == "experimental")


# ----------------------------------------------------------------- every result that bands


def _blip() -> Any:
    from tests.unit.summary_fixtures.longitudinal_records import blip_projection

    return blip_projection()


def _structural() -> Any:
    from tests.unit.summary_fixtures.longitudinal_records import snmm

    return snmm()


def _riesz() -> Any:
    from tests.unit.summary_fixtures.point_tmle import riesz_direct

    return riesz_direct()


def _continuous() -> Any:
    from tests.unit.summary_fixtures.survival_continuous import bootstrapped

    return bootstrapped()


def _continuous_longitudinal() -> Any:
    from tests.unit.summary_fixtures.survival_longitudinal import fitted

    return fitted()


#: Each result class with estimates, a table and a band, and a fit of it.
BANDED: dict[str, tuple[Callable[[], Any], str]] = {
    "TMLEResult": (_point, "simultaneous"),
    "RieszResult": (_riesz, "simultaneous"),
    "LongitudinalResult": (_survival, "simultaneous"),
    "BlipProjectionResult": (_blip, "simultaneous"),
    "StructuralNestedMeanResult": (_structural, "simultaneous"),
    "ContinuousSurvivalResult": (_continuous, "simultaneous"),
    "ContinuousLongitudinalResult": (_continuous_longitudinal, "simultaneous"),
    "DoseResponseResult": (_dose, "band"),
}


def _result_classes() -> dict[str, type]:
    """Every dataclass of the package that holds estimates, a band and a ``to_frame``."""
    found: dict[str, type] = {}
    for module in pkgutil.walk_packages(cleverly.__path__, "cleverly."):
        if module.name.endswith("__main__"):
            continue
        try:
            members = vars(importlib.import_module(module.name))
        except ModuleNotFoundError as error:
            # A module of an optional extra this environment lacks, never one of the package.
            assert not str(error.name).startswith("cleverly"), error
            continue
        for value in members.values():
            if not (isinstance(value, type) and dataclasses.is_dataclass(value)):
                continue
            names = {item.name for item in dataclasses.fields(value)}
            banded = "estimates" in names and names & {"simultaneous", "band"}
            if banded and hasattr(value, "to_frame"):
                found[value.__name__] = value
    return found


def test_the_sweep_names_every_result_that_holds_a_band() -> None:
    assert set(_result_classes()) == set(BANDED)


@pytest.mark.parametrize("name", sorted(BANDED))
def test_every_result_frame_carries_its_band(name: str) -> None:
    build, prefix = BANDED[name]
    result = _quiet(build)
    assert type(result).__name__ == name
    if prefix == "simultaneous":
        result = _with_band(result)
    band = result.band if prefix == "band" else result.simultaneous
    covered, _ = _check(result.to_frame(), band, prefix)
    assert covered == len(band.bands) >= 1


@pytest.mark.parametrize("name", ["ContinuousSurvivalResult", "ContinuousLongitudinalResult"])
def test_the_continuous_time_records_carry_the_band(name: str) -> None:
    result = _with_band(_quiet(BANDED[name][0]))
    band = result.simultaneous
    frame = _pandas(result.curve())
    assert set(frame["band_support"].dropna()) == {band.support.label}
    assert set(frame["band_support_reason"].dropna()) == {band.support.reason}
    assert set(frame["band_support_limits"].dropna()) == {";".join(band.support.limits)}
    record = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    records = [(record["simultaneous"], band)]
    if getattr(result, "bootstrap_band", None) is not None:
        records.append((record["bootstrap"]["band"], result.bootstrap_band))
    for shown, held in records:
        assert shown["bands"] == {name: list(limits) for name, limits in held.bands.items()}
        assert shown["support"] == held.support.label
        assert shown["support_reason"] == held.support.reason
        assert tuple(shown["support_evidence"]) == held.support.evidence
        assert tuple(shown["support_limits"]) == held.support.limits
    plain = dataclasses.replace(result, simultaneous=None)
    assert plain.to_dict()["simultaneous"] is None
    assert not any(column.startswith("band_") for column in plain.curve().columns)
