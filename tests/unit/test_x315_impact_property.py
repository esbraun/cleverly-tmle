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
