"""Fixed X315 max-T ledger checks. No study draws or model fits."""

import pandas as pd
import pytest

from tests.diagnostics.x315_impact.property_reader import PropertyReader, _read
from tests.studies import variable_importance as vi
from tests.studies import variable_importance_properties as vp


def test_exact_boundaries_match_registered_reader():
    reader = PropertyReader(vp, vp_cells())
    frame = reader.frame.copy()
    for i, row in frame.iterrows():
        if row.role == "diagnostic":
            continue
        if row.property == vi.POWER:
            low = high = 0.8
        elif row.property == vi.FWER_CALIBRATION:
            low, high = vp.cell_alpha(row.cell) * 0.5, vp.ceiling(row.cell)
        else:
            low = high = vp.ceiling(row.cell)
        frame.loc[i, ["rejection_ci_lower", "rejection_ci_upper"]] = [low, high]
    vp.multiplicity_verdicts(frame)
    decisions = _read(vp, frame)
    for _, row in frame.iterrows():
        key = row.property, row.cell
        if row.role == "diagnostic":
            assert key not in decisions
        else:
            assert decisions[key]["passed"] == row.passed == (row.role == "positive")


def vp_cells():
    return [
        (family, cell)
        for law in vi.GATED_LAWS
        for family, cell, role in vi.law_cells(law, "in_sample")
        if role != vi.DIAGNOSTIC and family != vi.CALIBRATION
    ]


def test_joint_error_rate_switch_projected_at_original_size():
    key = vi.FWER_CALIBRATION, "independent_null__in_sample__alpha05"
    reader = PropertyReader(vp, [key])
    frame = pd.DataFrame(
        [
            vp._row(
                *key,
                "positive",
                replicate=i,
                requested=12000,
                truth=0.05,
                estimate=(i + 1) / 10,
                rejected=False,
            )
            for i in range(10)
        ]
    )
    head = frame.copy()
    head.loc[0, ["rejected", "estimate"]] = [1, 0.01]
    summary = reader.summarize(frame, head)
    name = "/".join(key)
    switches = summary["switches"][name]["rejected"]
    assert switches["transitions"]["0->1"]["hits"] == 1
    assert switches["transitions"]["1->0"]["interval"]["high"] > 0
    assert switches["adjacent"][0]["shown"]["hits"] == 499 + 1200
    cell = summary["cells"][name]
    assert cell["projected"]["rejection_rate"] == pytest.approx(499 / 12000 + 0.1)
    assert cell["corrected_projection"]["passed"] is False
