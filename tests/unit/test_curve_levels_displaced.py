"""Deterministic X316 paired interval controls and exact coverage cutoffs."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.studies import curve_levels_displaced as displaced
from tests.studies.curve_levels import WAVE_A
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.properties import PropertyCell
from tests.studies.evidence.property_verdicts import apply_shared_verdicts, finish
from tests.studies.point_survival_curve_properties import STUDY

_LEVEL = WAVE_A[0].levels[0]
_DESIGN = replace(WAVE_A[0], levels=(_LEVEL,))
_FAMILY = "curve_level_displaced_interval"
_CELL = "arm0_t1__displaced_control"
_BASE = "arm0_t1__correctly_specified"


def test_paired_declarations() -> None:
    for design in WAVE_A:
        sources = [
            PropertyCell(
                "interval_calibration",
                f"{level.plan}_t{level.visit}__correctly_specified",
                object(),
                object,
                object,
                design.n,
                200,
                design.seed,
                estimand=level.name,
            )
            for level in design.levels
        ]
        edges = {}
        controls = displaced.declared_cells(sources)
        for source, control, level in zip(sources, controls, design.levels, strict=True):
            name = f"{level.plan}_t{level.visit}__displaced_control"
            assert control == replace(source, property=_FAMILY, cell=name, role="control")
            edges[f"interval_calibration/{source.cell}"] = (f"{_FAMILY}/{name}",)
        assert displaced.derived_cells(design) == edges
        assert len(edges) == len(design.levels)


def _rows(hits: int, count: int = 200) -> pd.DataFrame:
    # All but the last 5% cover before displacement. Only negative errors
    # cover afterwards. Use asymmetric widths and a deliberately different SE.
    ids = np.arange(count)
    sd = _LEVEL.efficiency_sd / sqrt(_DESIGN.n)
    estimate = _LEVEL.truth + np.where(ids < hits, -1, np.where(ids < 0.95 * count, 0, 3)) * sd
    lower = estimate - 1.85 * sd
    upper = estimate + 1.98 * sd
    positive = pd.DataFrame(
        {
            "property": "interval_calibration",
            "cell": _BASE,
            "role": "positive",
            "replicate": ids,
            "n": _DESIGN.n,
            "requested_replicates": count,
            "failed_replicates": 0,
            "truth": _LEVEL.truth,
            "estimate": estimate,
            "std_error": 1.1 * sd,
            "covered": (lower <= _LEVEL.truth).astype(int),
            "rejected": (lower > 0).astype(int),
            "lower": lower,
            "upper": upper,
        }
    )
    return pd.concat([positive, displaced.controls(positive, _DESIGN)], ignore_index=True)


def _summary(rows: pd.DataFrame) -> pd.DataFrame:
    controls = rows.loc[rows["property"] == _FAMILY]
    summary, rates = apply_shared_verdicts(controls, STUDY, rate_labels=())
    displaced.displaced_verdicts(summary, STUDY.margins)
    return finish(summary, rates)


# Largest k such that P_{p=.92}(Bin(R,p) <= k) < .005, and the adjacent red count.
@pytest.mark.parametrize(("count", "cutoff"), [(200, 172), (4800, 4366)])
@pytest.mark.parametrize("extra", [0, 1])
def test_exact_cutoff(count: int, cutoff: int, extra: int, tmp_path: Path) -> None:
    hits = cutoff + extra
    rows = _rows(hits, count)
    artifact = tmp_path / "replicates.parquet"
    rows.iloc[::-1].to_parquet(artifact, index=False)
    restored = pd.read_parquet(artifact)
    displaced.validate_artifact(restored, _DESIGN)
    summary = _summary(restored)
    row = summary.iloc[0]
    assert row["cell"] == _CELL
    assert row["replicates"] == count and row["coverage"] == hits / count
    assert (row["coverage_ci_upper"] < 0.92) == (extra == 0)
    assert row["passed"] == row["property_passed"] == (extra == 0)
    (rule,) = pf.declared_rules([_FAMILY], module=displaced)
    read = pf.rule_verdicts(rule, summary, pf.Context(STUDY, restored, summary))
    pd.testing.assert_frame_equal(read, summary[read.columns])
    assert _summary(rows).iloc[0]["passed"] == row["passed"]


def test_unshifted_nominal_interval_fails_control() -> None:
    rows = _rows(100)
    assert _summary(rows).iloc[0]["passed"]
    mask = rows["property"] == _FAMILY
    for column in ("lower", "upper"):
        rows.loc[mask, f"shifted_{column}"] = rows.loc[mask, column]
    rows.loc[mask, "covered"] = rows.loc[~mask, "covered"].to_numpy()
    summary = _summary(rows)
    assert summary.iloc[0]["coverage"] == 0.95
    assert not summary.iloc[0]["passed"]
    with pytest.raises(ValueError):
        displaced.validate_artifact(rows, _DESIGN)
    summary.loc[0, "coverage_ci_upper"] = 0.92
    displaced.displaced_verdicts(summary, STUDY.margins)
    assert not summary.iloc[0]["passed"]


@pytest.mark.parametrize(
    "column",
    [
        "truth",
        "estimate",
        "std_error",
        "lower",
        "upper",
        "displacement",
        "shifted_lower",
        "shifted_upper",
        "covered",
        "rejected",
        "replicate",
        "role",
        "cell",
    ],
)
def test_corrupt_control(column: str) -> None:
    rows = _rows(100)
    i = rows.index[rows["property"] == _FAMILY][0]
    if column in ("covered", "rejected"):
        rows.loc[i, column] = 1 - rows.loc[i, column]
    elif column in ("cell", "role"):
        rows.loc[i, column] = "wrong"
    else:
        rows.loc[i, column] += 1
    with pytest.raises(ValueError):
        displaced.validate_artifact(rows, _DESIGN)


@pytest.mark.parametrize("hits", [171, 172])
def test_recorded_gap_and_worst_case(hits: int) -> None:
    rows = _rows(hits)
    rows = rows.loc[rows["replicate"] != 180].copy()
    rows["failed_replicates"] = 1
    names = f"interval_calibration/{_BASE};{_FAMILY}/{_CELL}"
    lost = pd.DataFrame([{"group_id": "paired", "scenarios": names, "replicates": "180"}])
    displaced.validate_artifact(rows, _DESIGN, lost)
    with pytest.raises(ValueError):
        displaced.validate_artifact(rows, _DESIGN)
    with pytest.raises(ValueError):
        displaced.validate_artifact(rows, _DESIGN, lost.assign(replicates="179"))
    summary = _summary(rows)
    assert summary.iloc[0]["passed"]
    module = SimpleNamespace(PROPERTY_RULES=displaced.PROPERTY_RULES, FAILURE_BOUND=0.01)
    accounting = pf.property_accounting(rows, lost, summary, record=STUDY, module=module)
    leg = accounting.loc[accounting["leg"] == "displaced coverage below band"].iloc[0]
    assert leg["requested"] == 200 and leg["failed"] == 1
    assert "j=1 covered" in leg["imputation"]
    assert leg["complete_case"] > 0
    assert (leg["worst_case"] > 0) == (hits == 171)
    result = pf.correct_properties(summary, accounting, module=module).iloc[0]
    assert result["passed"] == result["property_passed"] == (hits == 171)


def test_rejection_uses_shifted_endpoints_and_includes_zero() -> None:
    rows = _rows(100).iloc[:200].copy()
    shift = 2 * _LEVEL.efficiency_sd / sqrt(_DESIGN.n)
    rows.loc[:2, "lower"] = [-2 * shift, -shift, -0.5 * shift]
    rows.loc[:2, "upper"] = [-1.5 * shift, shift, shift]
    rows.loc[:2, "estimate"] = [-1.75 * shift, 0, 0.25 * shift]
    rows["rejected"] = ((rows.lower > 0) | (rows.upper < 0)).astype(int)
    rows["covered"] = rows.truth.between(rows.lower, rows.upper).astype(int)
    controls = displaced.controls(rows, _DESIGN)
    assert rows.rejected.iloc[:3].tolist() == [1, 0, 0]
    assert controls.rejected.iloc[:3].tolist() == [1, 0, 1]
    assert controls.loc[1, "shifted_lower"] == 0
    # A rounding-sized mutation still cannot cross a decision boundary silently.
    controls.loc[1, "shifted_lower"] = 1e-16
    with pytest.raises(ValueError):
        displaced.validate_artifact(pd.concat([rows, controls], ignore_index=True), _DESIGN)
