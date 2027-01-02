"""Find reasons with no destination before running estimator tests."""

import re
from pathlib import Path

import pytest

from cleverly._inference_status import STATUS_RECORDS, supplies_inference
from cleverly._support import registered_rows
from cleverly.effect_curves import SCORE_REASONS
from tests.caution_homes import HOMES, check_home


def test_reason_destinations() -> None:
    root = Path(__file__).parents[2] / "src" / "cleverly"
    constants = set()
    for path in root.rglob("*.py"):
        constants.update(
            re.findall(
                r"^([A-Z_0-9]+_REASONS?)[: ]", path.read_text(encoding="utf-8"), re.MULTILINE
            )
        )
    assert not (constants | set(SCORE_REASONS) | set(STATUS_RECORDS)) - HOMES.keys()
    assert {f"row:{row.id}" for row in registered_rows()} == {
        key for key in HOMES if key.startswith("row:")
    }
    for key in STATUS_RECORDS:
        assert (HOMES[key] == "withhold") == (not supplies_inference(key))


def test_unmapped_audit_values_fail() -> None:
    check_home("influence_curve", "T01.binary", "Row T01.binary covers this configuration.")
    for fields in (
        ("unknown_status", None, ""),
        (None, "unknown_row", ""),
        (None, None, "Unknown reason."),
        (None, None, "Row T01.binary covers this configuration. Unknown reason."),
        (None, None, "Row T01.binary covers this configuration, with an unknown limit."),
    ):
        with pytest.raises(ValueError):
            check_home(*fields)
