"""Check named components against the history counts of single-draw fits."""

from typing import Any

from cleverly._inference_status import ARM_SUPPORT_FLOOR, SPARSE_ARM_STATUS, STATUS_RECORDS
from cleverly.estimators._arm_leverage import uncorrected_arm_note
from cleverly.longitudinal.estimator import _HISTORY_ROWS


def check_components(
    result: Any, contrast: str, names: list[str], sparse: str | None = None
) -> None:
    status = STATUS_RECORDS[SPARSE_ARM_STATUS]
    for report in (result, *result.repeats):
        parts = report.estimates[contrast].components
        assert [x.name for x in parts] == names
        for part in parts:
            level = report.estimates[part.name]
            assert part.support == level.support
            # Already experimental draws keep their original reasons on carry.
            expected = report is result and part.name == sparse
            assert (status.reopened_by in part.support.evidence) == expected
            if expected:
                key = part.name.split("[", 1)[1][:-1]
                count = result.fits[key].effective_n
                note = uncorrected_arm_note(count, ARM_SUPPORT_FLOOR, _HISTORY_ROWS)
                assert note is not None and note in part.support.reason
                assert status.shown_reason in part.support.reason
