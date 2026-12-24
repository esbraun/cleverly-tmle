"""Fixed committed X315 property anchors and synthetic endpoint checks."""

import json
from importlib import import_module

import pytest

from tests.diagnostics.x315_impact.property_reader import LADDER, D, K, PropertyReader, _adjacent


@pytest.mark.parametrize(
    "study,cells",
    [
        (
            "canonical",
            [
                (K, "correctly_specified"),
                (D, "treatment_correct"),
                ("type_i_error", "sharp_null"),
                ("power", "alternative"),
                *((LADDER, "n_" + str(n)) for n in (500, 2000, 8000)),
            ],
        ),
        ("weighted_tmle", [(K, "ate__correctly_specified")]),
        ("learned_weighted_tmle", [(K, "ate__treatment_correct")]),
        (
            "option_treatment_adjustment",
            [
                (D, "treatment_correct"),
                ("instrument_slow_outcome", "n16000"),
                (K, "in_sample__correctly_specified"),
            ],
        ),
        (
            "option_outcome_by_arm",
            [(D, "treatment_correct"), (K, "in_sample_binary__correctly_specified")],
        ),
        (
            "option_stopping_point",
            [
                ("residual_witness", "binary_sv_one_step__witness"),
                ("residual_necessity", "ln_ey1__plain"),
                (K, "binary_ss_newton__widened"),
            ],
        ),
        (
            "in_sample_design_width",
            [
                (K, "confounded_4k__correctly_specified"),
                ("inside_limit", "confounded_4k"),
                ("label_supported", "mechanism_4k"),
            ],
        ),
        ("omitted_variable_bound", [(K, "ate_lower__correctly_specified")]),
    ],
)
def test_committed(study, cells):
    module = import_module(f"tests.studies.{study}_properties")
    anchor = PropertyReader(module, cells).anchors()
    json.dumps(anchor, allow_nan=False)
    for key in cells:
        assert anchor["cells"]["/".join(key)]["moving"]
    if study.startswith("option_") and (D, "treatment_correct") in cells:
        fixed = anchor["cells"][D + "/both_wrong"]
        assert fixed["decision"]["passed"] and not fixed["moving"]


def test_preserve_total():
    assert _adjacent([0, 4, 6], [1, -2, 1], 3, 10) == []
    assert _adjacent([0, 4, 6], [1, -1, 0], 3, 10) == [(3, 1, 6), (4, 0, 6)]


def _null():
    import pandas as pd

    from tests.studies import canonical_properties

    reader = PropertyReader(canonical_properties, [("type_i_error", "sharp_null")])
    frame = pd.DataFrame(
        [
            {
                "property": "type_i_error",
                "cell": "sharp_null",
                "role": "positive",
                "replicate": i,
                "n": 1000,
                "estimate": 0.01 * i,
                "truth": 0.0,
                "std_error": 0.1,
                "covered": 1,
                "rejected": 0,
            }
            for i in range(10)
        ]
    )
    return reader, frame


def test_paired_switch_and_loss():
    reader, frame = _null()
    key = "type_i_error/sharp_null"
    head = frame.copy()
    head.loc[0, ["covered", "rejected"]] = [0, 1]
    head.loc[1, "failure"] = True
    result = reader.summarize(frame, head)
    json.dumps(result, allow_nan=False)
    table = result["switches"][key]["covered"]
    assert table["overlap"] == 9
    assert table["transitions"]["1->0"]["hits"] == 1
    assert table["transitions"]["0->1"]["interval"]["high"] > 0
    cell = result["cells"][key]
    assert cell["corrected_projection"]["passed"] is False
    assert table["adjacent"][0]["lost"] == 40
    assert cell["head"]["accounting"]
    assert cell["head"]["lost"] == 1
    assert cell["projected"]["coverage"] == pytest.approx(0.97 - 1 / 9)


def test_pairing():
    reader, frame = _null()
    with pytest.raises(ValueError, match="missing partner"):
        reader.summarize(frame, frame.iloc[:-1])
    with pytest.raises(ValueError, match="prefix"):
        reader.summarize(frame, frame.iloc[1:])
    result = reader.summarize(frame, frame)
    key = "type_i_error/sharp_null"
    assert result["cells"][key]["decision"] == reader.anchors()["cells"][key]["decision"]


def test_rate_ratio_translation(monkeypatch):
    """Fixed arrays exercise the pairing logic without drawing bootstrap samples."""
    import numpy as np
    import pandas as pd

    from tests.studies import canonical_properties
    from tests.studies.evidence import properties as prop

    def ratios(groups, **kwargs):
        return [{"se_ratio": np.array([0.9, 1.0, 1.1]) * g.std_error.mean()} for g in groups]

    def rates(values, truth, statistic, *, replicates, seed):
        return np.full(replicates, prop.rate_observed(values, truth, statistic))

    monkeypatch.setattr(prop, "ratio_draws_each", ratios)
    monkeypatch.setattr(prop, "rate_draws", rates)
    cells = [
        (K, "correctly_specified"),
        (D, "treatment_correct"),
        *((LADDER, "n_" + str(n)) for n in (500, 2000, 8000)),
    ]
    reader = PropertyReader(canonical_properties, cells)
    _, rows = _null()
    frame = pd.concat(
        [
            rows.assign(
                property=f,
                cell=c,
                n=reader.rows.loc[(f, c), "n"],
                truth=reader.rows.loc[(f, c), "truth"],
            )
            for f, c in cells
        ],
        ignore_index=True,
    )
    head = frame.copy()
    head.loc[head.property == K, "std_error"] *= 3
    result = reader.summarize(frame, head)
    json.dumps(result, allow_nan=False)
    name = K + "/correctly_specified"
    assert result["cells"][name]["decision"]["passed"] is False
    assert name + "/passed" in result["projected_failures"]
    assert result["smooth_shift_intervals"][name]["se_ratio"]["low"] == pytest.approx(0.1802)
    assert result["smooth_shift_intervals"]["root_n_rate/reported_se"]["slope"]["high"] == 0.0


def test_count_sensitivity_preserves_endpoint_decision():
    from tests.diagnostics.x315_impact.property_reader import _count_conflicts

    reader, frame = _null()
    name = "type_i_error/sharp_null"
    result = reader.summarize(frame, frame)
    assert result["review_count_conflicts"] == {}
    decision = result["cells"][name]["decision"]
    switches = result["switches"][name]
    case = switches["rejected"]["adjacent"][0]
    bound = next(
        leg["boundary"] for leg in decision["boundaries"] if leg["endpoint"] == "rejection_ci_upper"
    )
    case["filled_high"]["interval"]["high"] = bound
    assert _count_conflicts(decision, switches) == {}
    case["filled_high"]["interval"]["high"] = bound + 0.001
    switches["covered"]["adjacent"] = []
    assert _count_conflicts(decision, switches) == {
        "rejection_ci_upper": ["0/filled_high"],
        "coverage_ci_lower": ["no feasible adjacent counts"],
    }
    assert decision["passed"]


def test_property_manifest_guards():
    from dataclasses import replace

    reader, _ = _null()
    original = reader.record
    reader.record = replace(original, resampling_seed=234567)
    with pytest.raises(ValueError, match="configuration changed"):
        reader.anchors()
    reader.record = original
    reader.table_hash = "stale"
    with pytest.raises(ValueError, match="hash mismatch"):
        reader.anchors()
